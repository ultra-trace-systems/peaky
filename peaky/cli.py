"""Console entry point for `peaky` (alias: `mascope-assign`).

Subcommands:
  setup          one-command workspace bootstrap (.env + output/ + verify)
  install-skill  register SKILL.md as a Claude Code skill (~/.claude/skills/peaky/)
  list           discover data on the server (workspaces / datasets / batches / samples)
  assign         single-sample multi-pass assignment -> ledger/xlsx/md/json/gka.html
  batch          whole-batch pipeline: assign subset -> merge -> cluster -> Van Krevelen -> PDF
  pool           pool many same-chemistry batches (regex) into ONE unified ledger + per-group reports
  report         regenerate figures + PDF from an existing run folder (offline)
  gka            build the interactive rotating-GKA HTML from a ledger CSV (offline)
  publish        upload a ledger into Mascope's peak-assignment run ledger, so a
                 peaky run lands beside the in-app engine's (run selector, peak
                 inspector, batch overview, verification loop)
  curate         organise data (write API): create/rename/copy/move workspaces,
                 datasets, batches, samples (--dry-run previews; deletes need --yes)
  ms2            read MS2 from Mascope: `ms2 list` (what each sample holds),
                 `ms2 extract` (energy-resolved spectra + window inventory tables;
                 `--per-scan` adds the scans behind each spectrum, `--file`
                 rebuilds a raw file's MS2 from its per-scan metadata, e.g. a
                 targeted-MS2 file the server cannot read); `ms2 files` (an
                 instrument's raw files, `--check` reads the ones that need it);
                 `ms2 analyze` (offline: readings across energies, breakdown
                 curves + E50, fragment onsets and attribution)
  mcp            serve the pipeline over MCP (ChatGPT / Claude Desktop / Cursor)

Run `peaky <cmd> --help` for each. Heavy work runs on the host Python
(this package + mascope-sdk). A Mascope account/token is read from ~/.mascope/.env
(or --env / $MASCOPE_ENV / the process environment).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _require_creds() -> None:
    """Fail fast with an actionable message if no Mascope creds are resolvable
    (before any expensive work). Process env vars satisfy this without a file."""
    from peaky.io import io_mascope as IO

    if os.environ.get("PEAKY_REPLAY_DIR"):        # a replay (peaky/io/replay.py) needs and reads no .env
        return
    if os.environ.get("MASCOPE_URL") and os.environ.get("MASCOPE_ACCESS_TOKEN"):
        return
    path = IO._find_env()
    if not os.path.exists(path):
        sys.exit(
            "No Mascope credentials found.\n"
            f"  Looked for: {path}\n"
            "  Fix: copy .env.example to ~/.mascope/.env and fill in MASCOPE_URL +\n"
            "       MASCOPE_ACCESS_TOKEN, pass --env PATH, or export the two vars.")


def _friendly_server_error(e: Exception) -> str | None:
    """Map a raw SDK/HTTP exception to an actionable hint, or None if unrecognised."""
    return _friendly_hint(f"{type(e).__name__}: {e}")


def _friendly_hint(s: str) -> str | None:
    """`_friendly_server_error` on an error's text ('<type>: <message>')."""
    s = s.lower()
    if "403" in s or "attention required" in s or "cloudflare" in s:
        return ("Mascope is rate-limiting you (Cloudflare WAF 403). Wait 15-30 min "
                "with NO traffic, then retry — polling extends the block.")
    if "401" in s or "unauthorized" in s or "forbidden token" in s:
        return ("Authorization failed (401). Either MASCOPE_ACCESS_TOKEN expired "
                "(refresh it in your .env), or the token was minted for a different "
                "service — MASCOPE_SERVICE_NAME is bound per token: an `ai-agent` "
                "token answers 401 when presented as `mascope_sdk`, and vice versa. "
                "Check both the token and MASCOPE_SERVICE_NAME.")
    if "no peaks" in s or "no samples" in s or "no batches" in s or "404" in s \
            or "not found" in s:
        return ("Not found on the server. IDs can go stale when a server copy is "
                "renamed — re-fetch fresh names/ids with `peaky list`.")
    return None


def _run_guarded(fn) -> int:
    from peaky.io import replay as RP
    try:
        fn()
        return 0
    except SystemExit:
        raise
    except (RP.ReplayMiss, RP.ReplayCorrupt, RP.ReplayCacheAccess, RP.ReplayRefused) as e:   # a replay stopped
        print(f"\nREPLAY STOPPED: {type(e).__name__}: {e}", file=sys.stderr)
        return 3
    except RP.RecordExists as e:
        print(f"\nRECORD REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:                       # noqa: BLE001 — CLI boundary
        hint = _friendly_server_error(e)
        msg = f"\nERROR: {hint}\n  (raw: {type(e).__name__}: {e})" if hint \
            else f"\nERROR: {type(e).__name__}: {e}"
        print(msg, file=sys.stderr)
        if hint is None:
            # an unexpected error (no server hint): the traceback, so a batch crash can be located
            import traceback
            traceback.print_exc(file=sys.stderr)
        return 1


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_list(args) -> None:
    _require_creds()
    from peaky.io import io_mascope as IO

    if args.what == "workspaces":
        ws = IO.list_workspaces()
        col = "workspace_name" if "workspace_name" in ws.columns else ws.columns[0]
        print(f"{len(ws)} workspaces:")
        for v in ws[col].tolist():
            print("  ", v)
        return
    client = IO.connect()
    if args.what == "datasets":
        ds = IO.list_datasets(client)
        col = "dataset_name" if "dataset_name" in ds.columns else ds.columns[0]
        print(f"{len(ds)} datasets:")
        for v in ds[col].tolist():
            print("  ", v)
    elif args.what == "batches":
        if not args.dataset:
            sys.exit("`list batches` needs --dataset NAME "
                     "(see `peaky list datasets`)")
        bs = IO.list_batches(client, args.dataset)
        cols = [c for c in ("sample_batch_name", "polarity", "status") if c in bs.columns]
        print(f"{len(bs)} batches in {args.dataset!r}:")
        print(bs[cols].to_string(index=False) if cols else bs.to_string(index=False))
    elif args.what == "samples":
        if not (args.batch and args.dataset):
            sys.exit("`list samples` needs --batch NAME --dataset NAME")
        sl = IO.fetch_batch_samples(client, args.batch, dataset=args.dataset)
        cols = [c for c in ("sample_item_id", "sample_item_name", "datetime_utc",
                            "tic", "polarity") if c in sl.columns]
        print(f"{len(sl)} samples in {args.batch!r}:")
        print(sl[cols].to_string(index=False) if cols else sl.to_string(index=False))


def _resolve_reagent(args, *, with_profile: bool = False):
    """Return (adducts, context, note). Forces the analyte channels so a positive
    or sparse-match sample never silently falls back to [M-H]- (wrong polarity).
    `--reagent auto` that cannot name the reagent from the sample's own server
    matches STOPS (profiles.resolve raises; the CLI boundary prints the reason and
    the known reagents) -- it no longer hands assign.run adducts=None, whose
    per-sample default is [M-H]-.

    `with_profile=True` appends the resolved ReagentProfile itself (None when
    --adducts forced the channels), which
    the caller needs for the profile's own tuning: the noise-edge gate multiple,
    the labelled-reagent isotopic purity, and the profile's label -- the second
    piece of run metadata the reference-list unlock reads, exactly as
    `assign_batch.run` and the MCP `assign_sample` tool pass it, so the same run
    activates the same lists whichever entry point starts it.
    Opt-in so the plain 3-tuple callers are untouched."""
    from peaky.chem import profiles

    def out(adducts, context, note, prof=None):
        return (adducts, context, note, prof) if with_profile \
            else (adducts, context, note)

    config = getattr(args, "reagent_config", None)
    if args.adducts:
        return out(list(args.adducts), (args.context or "ambient-air"),
                   f"forced adducts={list(args.adducts)}")
    if args.reagent and args.reagent.lower() != "auto":
        prof = profiles.resolve(args.reagent, config=config)   # name/alias, no peaks needed
        return out(list(prof.adducts), (args.context or prof.context),
                   f"{prof.name} ({prof.label})", prof)
    # auto: detect from the sample's own peaks (cached, so assign.run reuses it)
    from peaky.io import io_mascope as IO

    client = IO.connect()
    raw = IO.fetch_peaks(client, args.sample_id, use_cache=not args.no_cache)
    prof = profiles.resolve("auto", raw, config=config)   # raises: stop, never guess
    return out(list(prof.adducts), (args.context or prof.context),
               f"auto-detected {prof.name} ({prof.label})", prof)


def _add_progress_flag(p) -> None:
    """`--progress` / `--no-progress`, shared by assign / batch / pool.

    Default None, NOT False: the window is on by default at an interactive
    terminal, so the parser must be able to say "unset" and let `progress.enabled`
    decide. `store_true` would have made every run an explicit opt-out."""
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None,
                   help="live progress window (Tk) for the run: sample/stage bars, "
                        "elapsed + ETA, running per-file totals (M0, tiers, unexplained "
                        "share, admitted by occurrence) while the files are assigned, "
                        "and the run's merged stats + total runtime when it finishes. "
                        "ON by default at an interactive terminal; --no-progress turns "
                        "it off, and it is off anyway for a pipe, a CI job or a "
                        "skill-driven run. Falls back to a one-line terminal status "
                        "with no display, and always on macOS. The finished window is "
                        "held open to be read for at most PEAKY_PROGRESS_HOLD_S seconds "
                        "(default 600; 0 disables the hold) at an interactive terminal, "
                        "and also off one whenever it was asked for explicitly (this "
                        "flag, or PEAKY_PROGRESS=1) and a window actually opened, e.g. "
                        "a nohup run with DISPLAY set; Close or Ctrl-C ends the hold at "
                        "once, and everything in it is also on stdout. The terminal "
                        "fallback never waits. Env PEAKY_PROGRESS=0/1 overrides the "
                        "default.")


def _progress_hold_note(prog) -> None:
    """A held window (`progress.hold_wanted`: an interactive terminal, or a
    window asked for explicitly that really came up) stays up after the run so
    the stats panel can be READ; the command therefore returns when the window
    is closed (or after PEAKY_PROGRESS_HOLD_S seconds). Say so, or it looks
    like a hang -- on a nohup run this lands in the log, which is where whoever
    wonders why the process is still alive will look. Everything above is
    already on stdout, so closing the window (or Ctrl-C) loses nothing. Prints
    only when the hold is actually on: `prog.hold` is already False for a
    pipe / CI / the terminal fallback / a zero hold."""
    try:
        if prog.ui is not None and prog.hold and prog.ui.alive():
            from peaky import progress as PG
            print("\n[progress] run complete — close the progress window to exit "
                  f"(or press Ctrl-C; it closes itself after {PG.hold_seconds():.0f} s, "
                  "PEAKY_PROGRESS_HOLD_S).", flush=True)
    except Exception:
        pass


#: the one line a single-sample `assign --corroborate` logs: the flag feeds a batch's merge vote (which a single
#: sample does not have) and a batch's other-source partner tag (never a level unlock; it can anchor a series exclusion)
CORROBORATE_IGNORED = ("[levels] --corroborate ({n} source(s)) is ignored here: a single-sample run has no merge "
                       "vote and no other-source partners (both are a batch's); this sample's evidence levels are "
                       "its file levelled alone")


def cmd_assign(args) -> None:
    _apply_universe_flags(args)
    _require_creds()
    from peaky.assignment import assign
    from peaky.io import io_mascope
    from peaky.assignment import passes
    from peaky.chem import profiles
    from peaky import progress as PG

    side = _side_channels_arg(getattr(args, "side_channels", None))   # stops on a bad adduct, before any work
    # the reagent first: the profile may carry its own height-gate multiple, and
    # the flag (default None = not given) outranks it.
    adducts, context, note, prof = _resolve_reagent(args, with_profile=True)
    print(f"[reagent] {note}; adducts={adducts}; context={context}")
    cfg = passes.PassConfig(ppm=args.ppm, search_ppm=args.search_ppm,
                            height_cutoff_cps=args.height_cutoff,
                            occurrence_min=args.occurrence_min)
    if getattr(args, "tof_flag_mz", None) is not None:
        cfg.tof_flag_mz = args.tof_flag_mz
    if getattr(args, "no_sidelobe_guard", False):
        cfg.sidelobe_guard = False
    if getattr(args, "iso_child_owner", False):
        cfg.iso_child_owner = True
    if getattr(args, "stable_ties", False):
        cfg.stable_ties = True
    if getattr(args, "iso_response", None):
        cfg.iso_response = args.iso_response
    if getattr(args, "iso_merge", False):
        cfg.iso_merge = True
    if getattr(args, "iso_absence_pdet", None) == "on":
        cfg.iso_absence_pdet = True
    if getattr(args, "iso_absence_reagent_line", None) == "on":
        cfg.iso_absence_reagent_line = True
    if getattr(args, "isotope_guard", None):
        cfg.isotope_guard = args.isotope_guard
    profiles.apply_height_cutoff_x_edge(cfg, prof,
                                        explicit=args.height_cutoff_x_edge, log=print)
    profiles.apply_ion_only_channels(cfg, prof, log=print)
    # the profile's declared side channels, unless --side-channels chose (a forced
    # --adducts list has no profile: closed unless asked for)
    profiles.apply_side_channels(cfg, prof, explicit=side, log=print)
    # the labelled-reagent purity rides on the same resolved profile
    purity = getattr(prof, "purity", None)
    od = Path(args.output_dir).expanduser()
    od.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    base = od / f"{args.sample_id}_{stamp}"

    # context-unlock the reference peaklists, exactly as the batch path does, so a
    # single-sample run gets the same selection prior + rescue-verify and its
    # manifest records which list versions shaped them. A lone sample has no batch
    # name, so its metadata is the context + the reagent label -- the same pair the
    # MCP tool passes, and the batch path's minus the batch name -- so it is
    # contaminants-only unless one of them names a chemistry.
    from peaky.assignment import reflists as RL

    reagent_label = getattr(prof, "label", "") or ""
    reflists_active, tags, rl_record = RL.activate(context, reagent_label, record=True,
                                                   fields=("context", "reagent label"),
                                                   include=getattr(args, "lists", None))
    if reflists_active:
        print(f"[reflists] active: {RL.active_versions(reflists_active)} "
              f"(context {sorted(tags) or 'contaminants-only'})")

    ts_peaks = None
    if args.ts_batch:
        client = io_mascope.connect()
        ts_peaks = client.load_peaks(dataset=args.ts_dataset, batches=args.ts_batch,
                                     matches=False, areas=False, heights=True,
                                     average=False, confirm_above=None)
        print(f"[ts] loaded {len(ts_peaks)} peaks across "
              f"{ts_peaks['sample_item_id'].nunique()} samples")
    occurrence = None
    if ts_peaks is not None and (isinstance(args.occurrence_min, str) or args.occurrence_min > 0):
        from peaky.assignment import admission as ADM
        from peaky.batch import sampling as SS
        # binned at the one batch tolerance so this table equals the one `peaky
        # batch` builds for the same batch (same bins, same Otsu split)
        occurrence = ADM.bin_occurrence(ts_peaks, tol_ppm=SS.BATCH_TOL_PPM)
        _thr = ADM.resolve_threshold(cfg, occurrence)
        _nsp = int(occurrence.attrs.get("n_samples", 0))
        print(f"[ts] admission: threshold {_thr} ({args.occurrence_min!r}, "
              f"{len(occurrence)} m/z bins at {SS.BATCH_TOL_PPM:g} ppm over {_nsp} spectra); "
              + (f"{int((occurrence['occurrence'] >= _thr).sum())} of {len(occurrence)} bins "
                 f"persist above it" if _thr is not None
                 # say WHICH of the four reasons, not just that it is off -- the
                 # same account `peaky batch` gives of the same batch
                 else f"persistence path off: {ADM.why_off(cfg, occurrence)}"))

    # --corroborate feeds a batch's merge vote and its other-source partner tag;
    # a single sample has neither (its evidence level is the file levelled alone)
    if getattr(args, "corroborate", None):
        print(CORROBORATE_IGNORED.format(n=len(args.corroborate)))
    # `prog` IS the log callable (a transparent pass-through to print whenever
    # the window is off), so the run below is identical either way.
    with PG.open_progress(f"peaky \u00b7 assign {args.sample_id}",
                          flag=args.progress, n_samples=1) as prog:
        prog.phase("assign")            # the TS fetch above is already over
        out = assign.run(args.sample_id, context, cfg=cfg, use_cache=not args.no_cache,
                         do_pass2=not args.no_pass2, do_pass3=not args.no_pass3,
                         do_pass4=not args.no_pass4, do_pass5=not args.no_pass5,
                         resolving_power=args.resolving_power,
                         adducts=adducts, ts_peaks=ts_peaks, label_purity=purity,
                         occurrence=occurrence, reflists_active=reflists_active,
                         reagent_profile=getattr(prof, "name", None), reflists_context=rl_record,
                         log=prog, checkpoint_dir=str(od / "checkpoints"))
        # Nothing on this path logs the `(i/N) done` line assign_batch emits, so
        # say it directly: the one sample is in (samples bar 1/1) and the stages
        # that just ran are this run's real stage count (stage bar full).
        prog.sample_done()
        prog.phase("report")            # writing xlsx/md/gka is not "done" yet
        _write_assign_outputs(args, out, base)
        prog.finish(out.get("stats"))
        _progress_hold_note(prog)


def _claims_text(claims) -> str:
    """'identified N | neutral N | ion N | tentative N | reagent N | not assessed N'
    from a claim tally ({claim: n}, in evidence.CLAIM_KEYS order: the four
    claims, then the two buckets), '' when there is none."""
    if not isinstance(claims, dict) or not claims:
        return ""
    return " | ".join(f"{k} {v}" for k, v in claims.items())


def _write_assign_outputs(args, out, base) -> None:
    """Write the single-sample run's artifacts + print its summary. Split out of
    cmd_assign so the progress window stays open across the write + report.
    On a TOF-class sample the ledger first takes the mass-only flag
    (assignment/mass_only.py; its tallies land in the manifest's stats), at the
    threshold `--tof-flag-mz` gave (the same value cmd_assign put on the cfg;
    the package default without one)."""
    from peaky.assignment import mass_only as MO
    from peaky.reporting import gka_widget
    from peaky.reporting import report

    led = out["ledger"]
    st0 = out.get("stats") or {}
    _thr = getattr(args, "tof_flag_mz", None)
    thr = MO.check_threshold(MO.DEFAULT_TOF_FLAG_MZ if _thr is None else _thr)
    flag = MO.flag_ledger(led, klass=MO.instrument_class(resolution=st0.get("resolution"),
                                                         instrument_types=[st0.get("instrument_type")]),
                          threshold=thr, halogen=st0.get("reagent_halogen"),
                          resolution=st0.get("resolution"))
    if isinstance(out.get("stats"), dict):
        out["stats"]["tof_flag"] = flag
    if flag["applied"]:
        print(MO.describe(flag))
    led.to_csv(f"{base}_ledger.csv", index=False)
    # the bright lines the sample's ledger leaves unexplained (batch/unidentified.py, the
    # sample as a one-file batch): the workbook's "Unidentified bright lines" sheet
    from peaky.batch import unidentified as UN
    try:
        unident = UN.build_single(led, st0.get("noise_edge_cps"), sample_id=args.sample_id)
    except Exception as e:  # noqa: BLE001 -- a diagnostic sheet never fails a finished run
        print(f"[report] WARNING the unidentified-lines sheet was not built: {type(e).__name__}: {e}")
        unident = None
    report.write_excel(led, f"{base}_assignments.xlsx", out["context"],
                       sample_id=args.sample_id, tof_flag_mz=thr, unidentified=unident)
    report.write_markdown(out, f"{base}_summary.md")
    manifest = {k: v for k, v in out.items() if k != "ledger"}
    Path(f"{base}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    Path(f"{base}_gka.html").write_text(
        gka_widget.render_html(gka_widget.build_points(led), args.sample_id, args.ppm),
        encoding="utf-8")  # HTML carries non-ASCII glyphs (▶/⏸); force UTF-8 on Windows
    # second widget over the UNEXPLAINED residual only — the honest place to hunt
    # for missed homologous structure
    un = led[led["role"] == "unexplained"]
    Path(f"{base}_gka_unexplained.html").write_text(
        gka_widget.render_html(
            gka_widget.build_points(un),
            f"{args.sample_id} — UNEXPLAINED residual ({len(un)} peaks)", args.ppm),
        encoding="utf-8")

    st = out["stats"]
    expl = 100 * (st["signal_by_role"]["M0"] + st["signal_by_role"]["iso_child"]
                  + st["signal_by_role"]["reagent"])
    cf = st.get("count_frac_by_role", {})
    print(f"\nwrote {base}_*.{{csv,xlsx,md,json,html}} (+ _gka_unexplained.html)")
    print(f"assigned {st['by_role']['M0']} | iso {st['by_role']['iso_child']} | "
          f"reagent {st['by_role']['reagent']} | unexplained {st['by_role']['unexplained']}")
    claims = _claims_text(((out.get("summaries") or {}).get("evidence") or {}).get("claims"))
    if claims:
        print(f"claims: {claims}")
    head = (f"peaks explained {100*(1-cf['unexplained']):.1f}% | " if cf else "")
    print(head + f"signal explained {expl:.1f}%  | "
          f"ledger problems: {out['problems'] or 'none'}")


def _sidelobe_cfg(args) -> dict:
    """{'cfg': a PassConfig with the side-lobe guard off (--no-sidelobe-guard), the isotope-line scoring chosen
    (--iso-response), the predicted-line merge (--iso-merge), the absent-line readings (--iso-absence-pdet,
    --iso-absence-reagent-line), the isotope guard's mode (--isotope-guard) and / or
    the isotope-child owner test (--iso-child-owner) and / or the stable tie order (--stable-ties)} when any was
    given, else {} (the run
    builds its default PassConfig)."""
    kw = {}
    if getattr(args, "no_sidelobe_guard", False):
        kw["sidelobe_guard"] = False
    if getattr(args, "iso_child_owner", False):
        kw["iso_child_owner"] = True
    if getattr(args, "stable_ties", False):
        kw["stable_ties"] = True
    if getattr(args, "iso_response", None):
        kw["iso_response"] = args.iso_response
    if getattr(args, "iso_merge", False):
        kw["iso_merge"] = True
    if getattr(args, "iso_absence_pdet", None) == "on":
        kw["iso_absence_pdet"] = True
    if getattr(args, "iso_absence_reagent_line", None) == "on":
        kw["iso_absence_reagent_line"] = True
    if getattr(args, "isotope_guard", None):
        kw["isotope_guard"] = args.isotope_guard
    if not kw:
        return {}
    from peaky.assignment import passes
    return {"cfg": passes.PassConfig(**kw)}


def _reference_ions_arg(args) -> None:
    """`--reference-ions`: hand the run's extra axis references to every reader (and spawned worker)."""
    path = getattr(args, "reference_ions", None)
    if path:
        import os
        from peaky.chem import reference_ions as RI
        if not os.path.exists(path):
            raise SystemExit(f"--reference-ions: no such file {path!r}")
        os.environ[RI.EXTRA_ENV] = os.path.abspath(path)


def cmd_batch(args) -> None:
    _apply_universe_flags(args)
    if getattr(args, "cross_set_strict", False) and not (getattr(args, "corroborate", None) or []):
        sys.exit("peaky batch: --cross-set-strict needs at least one --corroborate source -- without one "
                 "the switch would decide nothing.")
    if getattr(args, "cross_set_strict_scope", None) and not getattr(args, "cross_set_strict", False):
        sys.exit("peaky batch: --cross-set-strict-scope is valid only with --cross-set-strict -- it says where "
                 "the strict rule reads the partner's tier, and decides nothing without it.")
    if getattr(args, "cross_set_strict", False):
        # a TOF partner whose merged ledger or list-roles record cannot be read is refused before any work
        from peaky.assignment import evidence as _EV
        for src in getattr(args, "corroborate", None) or []:
            problem = _EV.cross_strict_source_problem(src)
            if problem:
                sys.exit(f"peaky batch: {problem}")
    _require_creds()
    _reference_ions_arg(args)
    from peaky import pipeline as PL
    from peaky import progress as PG
    from peaky.batch import slices as SL

    side = _side_channels_arg(getattr(args, "side_channels", None))   # stops on a bad adduct, before any work
    with PG.open_progress(f"peaky \u00b7 batch {args.batch}", flag=args.progress) as prog:
        res = PL.run_batch(batch=args.batch, dataset=args.dataset, reagent=args.reagent,
                           base_out=resolve_out_dir(args.out_dir), ts=args.ts,
                           subject=args.subject, do_report=not args.no_report,
                           config=args.reagent_config, k_min=args.k_min,
                           k_max=args.k_max, min_gain=args.min_gain,
                           residual=args.residual,
                           bright_sn=args.bright_sn, targeted=args.targeted,
                           residual_min_cps=args.residual_min_cps,
                           residual_k_max=args.residual_k_max,
                           episodes=args.episodes,
                           k_episode_max=args.k_episode_max,
                           episode_evidence=args.episode_evidence,
                           evidence_topup=getattr(args, "evidence_topup", False),
                           evidence_topup_tof=getattr(args, "evidence_topup_tof", False),
                           occurrence_min=args.occurrence_min,
                           height_cutoff_x_edge=args.height_cutoff_x_edge,
                           height_cutoff_cps=args.height_cutoff, n_jobs=args.jobs,
                           side_channels=side,
                           rolling_centre=getattr(args, "rolling_centre", False),
                           trace_label_order=getattr(args, "trace_label_order", "files"),
                           trace_first=getattr(args, "trace_first", False),
                           resolving_power=getattr(args, "resolving_power", None),
                           trace_episodes=getattr(args, "trace_episodes", False),
                           corroborate=list(getattr(args, "corroborate", []) or []),
                           **({"cross_set_strict": True} if getattr(args, "cross_set_strict", False) else {}),
                           # the scope only when it is not the default: a record without it reads "row"
                           **({"cross_set_strict_scope": args.cross_set_strict_scope}
                              if getattr(args, "cross_set_strict_scope", None) not in (None, "row") else {}),
                           tof_flag_mz=getattr(args, "tof_flag_mz", None),
                           mass_axis=getattr(args, "mass_axis", "auto"),
                           axis_fingerprints=getattr(args, "axis_fingerprints", "auto"),
                           axis_fingerprint_dir=getattr(args, "axis_fingerprint_dir", None),
                           lists=getattr(args, "lists", None),
                           tier_calibration=getattr(args, "tier_calibration", None),
                           tier_calibration_lent=getattr(args, "tier_calibration_lent", False),
                           **({"tier_calibration_force": True} if getattr(args, "tier_calibration_force", False)
                              else {}),
                           context=getattr(args, "context", None),
                           isotopologue_rows=not getattr(args, "no_isotopologue_gate", False),
                           slice_above=getattr(args, "slice_above", SL.SLICE_ABOVE_MIN),
                           slice_min=getattr(args, "slice_min", SL.SLICE_MIN),
                           refresh_slice_cache=getattr(args, "refresh_slice_cache", False), log=prog,
                           **_sidelobe_cfg(args))
        # the window's final numbers come from the RETURNED summary, never from
        # parsing the log -- exact by construction.
        prog.finish((res.get("assign") or {}).get("summary"))
        ctx = res["ctx"]
        print(f"\n[batch] done -> {ctx.out_dir} in {res.get('elapsed_s', '?')}s")
        claims = _claims_text((((res.get("assign") or {}).get("summary") or {})
                               .get("claims") or {}).get("merged"))
        if claims:
            print(f"  claims (merged): {claims}")
        if res.get("report_pdf"):
            print(f"  report: {res['report_pdf']}")
        if res.get("report_pdf_small"):
            print(f"  report (small): {res['report_pdf_small']}")
        _progress_hold_note(prog)


def cmd_pool(args) -> None:
    _apply_universe_flags(args)
    if getattr(args, "cross_set_strict", False) or getattr(args, "cross_set_strict_scope", None):
        sys.exit("peaky pool: --cross-set-strict (and --cross-set-strict-scope) is refused -- pool takes no --corroborate source, so the "
                 "switch would decide nothing. Use it on `peaky batch` with --corroborate RUN_DIR.")
    _require_creds()
    from peaky import pipeline as PL
    from peaky import progress as PG

    side = _side_channels_arg(getattr(args, "side_channels", None))   # stops on a bad adduct, before any work
    with PG.open_progress(f"peaky \u00b7 pool {args.batches}",
                          flag=args.progress) as prog:
        res = PL.run_pooled_batches(
            batches=args.batches, dataset=args.dataset, reagent=args.reagent,
            base_out=resolve_out_dir(args.out_dir), out_name=args.out_name,
            group_by=args.group_by, ts=args.ts, subject=args.subject,
            do_report=not args.no_report,
            per_group_reports=not args.no_group_reports, config=args.reagent_config,
            k_min=args.k_min, k_max=args.k_max, min_gain=args.min_gain,
            residual=args.residual, bright_sn=args.bright_sn, targeted=args.targeted,
            residual_min_cps=args.residual_min_cps, residual_k_max=args.residual_k_max,
            episodes=args.episodes, k_episode_max=args.k_episode_max,
            k_episode_group_max=args.k_episode_group_max, episode_scope=args.episode_scope,
            episode_evidence=args.episode_evidence, episode_full_search=args.episode_full_search,
            evidence_topup=args.evidence_topup, evidence_topup_tof=args.evidence_topup_tof,
            occurrence_min=args.occurrence_min,
            height_cutoff_x_edge=args.height_cutoff_x_edge,
            height_cutoff_cps=args.height_cutoff, n_jobs=args.jobs,
            side_channels=side,
            rolling_centre=getattr(args, "rolling_centre", False),
            trace_label_order=getattr(args, "trace_label_order", "files"),
            tof_flag_mz=getattr(args, "tof_flag_mz", None),
            mass_axis=getattr(args, "mass_axis", "auto"),
            axis_fingerprints=getattr(args, "axis_fingerprints", "auto"),
            axis_fingerprint_dir=getattr(args, "axis_fingerprint_dir", None),
            tier_calibration=getattr(args, "tier_calibration", None),
            tier_calibration_lent=getattr(args, "tier_calibration_lent", False),
            **({"tier_calibration_force": True} if getattr(args, "tier_calibration_force", False) else {}),
            isotopologue_rows=not getattr(args, "no_isotopologue_gate", False), log=prog,
            **_sidelobe_cfg(args))
        prog.finish((res.get("assign") or {}).get("summary"))
        ctx = res["ctx"]
        print(f"\n[pool] unified ledger -> {ctx.out_dir} in {res.get('elapsed_s', '?')}s")
        claims = _claims_text((((res.get("assign") or {}).get("summary") or {})
                               .get("claims") or {}).get("merged"))
        if claims:
            print(f"  claims (merged): {claims}")
        if res.get("report_pdf"):
            print(f"  report: {res['report_pdf']}")
        if res.get("group_runs"):
            print(f"  {len(res['group_runs'])} per-group reports:")
            for gr in res["group_runs"]:
                print(f"    {gr}")
        _progress_hold_note(prog)


def cmd_calibration(args) -> None:
    """`peaky calibration pool|show|compare`: the tier calibration as a file
    (assignment/calfile.py). Offline: reads finished run dirs and json files only."""
    from peaky.assignment import calfile as CF
    verb = args.cal_verb
    try:
        if verb == "pool":
            sr = None
            if args.scan_range:
                lo, hi = (float(x) for x in args.scan_range.replace(",", "-").split("-", 1))
                sr = [lo, hi]
            rec = CF.pool_runs(args.runs, allow_mixed=args.allow_mixed, scan_range=sr, log=print)
            sha = CF.write(rec, args.out)
            rec["_sha256"] = sha
            print(CF.show_text(rec) if args.verbose else "\n".join(CF.show_text(rec).splitlines()[:8]))
            print(f"[calibration] -> {args.out} (sha256 {sha})")
            if not rec["usable"]:
                print(f"[calibration] WARNING: the core is not usable: {rec['reason']}")
            return
        if verb == "show":
            print(CF.show_text(CF.load(args.json)))
            return
        if verb == "compare":
            a, b = CF.load(args.a), CF.load(args.b)
            print(json.dumps(CF.compare(a, b), indent=1) if args.json_out else CF.compare_text(a, b))
            return
    except CF.CalibrationError as e:
        sys.exit(f"[calibration] {e}")
    sys.exit(f"unknown calibration verb {verb!r}")


def cmd_relevel(args) -> None:
    """`peaky relevel <run dir> --out DIR [--tier-calibration cal.json]`: the
    evidence levels of a finished batch run again, offline, with a calibration
    json lent to the files no calibration reached (assignment/calfile.py)."""
    from peaky.assignment import calfile as CF
    try:
        rec = CF.load(args.tier_calibration) if args.tier_calibration else None
        if args.tier_calibration_lent and rec is None:
            sys.exit("[relevel] --tier-calibration-lent needs --tier-calibration PATH")
        force = bool(getattr(args, "tier_calibration_force", False))
        if force and rec is None:
            sys.exit("[relevel] --tier-calibration-force needs --tier-calibration PATH")
        from peaky.assignment.levels import universe as UV
        ukw = dict(universe=getattr(args, "universe", None), universe_roles=getattr(args, "universe_roles", None),
                   level_options=_level_options_arg(args) or None)
        if getattr(args, "names_only", False):
            if rec is not None:
                sys.exit("[relevel] --names-only re-names the run's own levels: no --tier-calibration")
            if getattr(args, "partner", None) or getattr(args, "without_partner", False):
                sys.exit("[relevel] --names-only re-derives no level: no --partner / --without-partner")
            out = CF.rename_run(args.run_dir, out_dir=args.out, log=print, **ukw)
            print(f"[relevel] names-only -> {args.out} ({out['n_pairs']} pairs; {out['n_level_changed']} moved; "
                  f"universe {(out.get('universe') or {}).get('version')})")
            return
        out = CF.relevel_run(args.run_dir, rec, out_dir=args.out, lent_ok=args.tier_calibration_lent, log=print,
                             hc0_table=getattr(args, "hc0_table", None), **ukw,
                             partner=getattr(args, "partner", None) or None,
                             without_partner=bool(getattr(args, "without_partner", False)),
                             **({"force": True} if force else {}))
    except CF.CalibrationError as e:
        sys.exit(f"[relevel] {e}")
    print(f"[relevel] -> {args.out} ({out['n_pairs']} pairs; read as {out['read_as']}"
          + (" (FORCED: the transfer check's refusal overridden)" if (out.get("transfer") or {}).get("overridden")
             else "")
          + (f"; {out['reason']}" if out["reason"] else "") + ")")


def report_inputs_of(run_dir: str) -> dict:
    """The `input` block of a run folder's run_manifest.json (batch_name,
    dataset, reagent, ...); {} when the folder has no readable manifest."""
    try:
        with open(os.path.join(run_dir, "run_manifest.json"), encoding="utf-8") as fh:
            inp = (json.load(fh) or {}).get("input")
    except (OSError, ValueError, AttributeError):
        return {}
    return inp if isinstance(inp, dict) else {}


def cmd_report(args) -> None:
    # offline: regenerate cluster figures + Van Krevelen + the PDF report from an
    # existing run folder's ledgers (no assignment, no network).
    from peaky import pipeline as PL
    from peaky.chem import profiles as P

    prof = P.resolve(args.reagent)
    run_dir = os.path.expanduser(args.run_dir)
    # the run's own record: the batch name titles the report and, with the
    # dataset name, unlocks the reference lists the run itself used -- without
    # it a regenerated report loses every chemistry-specific list
    inp = report_inputs_of(run_dir)
    ctx = PL.RunContext(
        out_dir=run_dir, batch_name=(args.batch or inp.get("batch_name") or prof.label),
        tag=(args.tag or prof.name), label=prof.label, when=None,
        run_id=(args.run_id or os.path.basename(run_dir.rstrip("/"))),
        generated=(args.generated or ""), profile=prof,
        dataset=(getattr(args, "dataset", None) or inp.get("dataset")))
    out = PL.generate_report(ctx, os.path.expanduser(args.ts), subject=args.subject)
    print("wrote", out.get("report_pdf"))
    if out.get("report_pdf_small"):
        print("wrote", out.get("report_pdf_small"), "(compressed)")


def cmd_mass_qc(args) -> None:
    """Measure a batch's mass axis against formula-certain reference ions."""
    import json

    from peaky import pipeline as PL
    from peaky.batch import massqc as MQ
    from peaky.chem import reference_ions as RI

    try:
        refs = RI.get(args.reagent)
    except KeyError as exc:
        sys.exit(str(exc))
    if args.ts:
        ts = PL.load(peaks=args.ts)
        label = os.path.basename(args.ts)
        # a run's per_file/_batch_ts.parquet carries the axis correction it applied
        # (mz_axis_ppm): judge the server's axis, as `peaky batch` does
        from peaky.batch import assign_batch as AB
        ts = AB.restore_axis(ts, log=print)
    else:
        if not (args.batch and args.dataset):
            sys.exit("mass-qc needs --ts <parquet>, or --batch and --dataset")
        _require_creds()
        from peaky.io import io_mascope as IO
        client = IO.connect()
        rb = IO.resolve_batch(client, args.batch, dataset=args.dataset)
        ts = PL.load(batch=rb.id, dataset=args.dataset, client=client)
        label = rb.name
    tol = args.tol_ppm if args.tol_ppm is not None else (6.0 if args.orbitrap else 12.0)
    print(f"[mass-qc] {label}: {ts['sample_item_id'].nunique()} spectra, {len(ts)} peaks; "
          f"{len(refs)} {args.reagent} reference ions; membership +-{tol:g} ppm, "
          f"probe +-{args.probe_ppm:g} ppm, wave in (m/z)^{'-' if args.orbitrap else '+'}1/2")
    # the instrument's own rules (massqc module note) -- the same judgement
    # `peaky batch --mass-axis auto` acts on
    table, v = MQ.run(ts, refs, tol_ppm=tol, tof=not args.orbitrap, probe_ppm=args.probe_ppm,
                      per_instrument=True)
    MQ.report(table, v, log=print)
    out = os.path.expanduser(args.out or ".")
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "mass_qc.csv"), index=False)
    v = dict(v, batch=label, reagent=args.reagent, tol_ppm=float(tol),
             probe_ppm=float(args.probe_ppm))
    with open(os.path.join(out, "mass_qc.json"), "w", encoding="utf-8") as fh:
        json.dump(v, fh, indent=1, default=str)
    print(f"[mass-qc] wrote {os.path.join(out, 'mass_qc.csv')} and mass_qc.json")


def cmd_gka(args) -> None:
    import pandas as pd

    from peaky.reporting import gka_widget

    led = pd.read_csv(args.ledger_csv)
    pts = gka_widget.build_points(led)
    out = args.out or (Path(args.ledger_csv).with_suffix("").as_posix() + "_gka.html")
    Path(out).write_text(
        gka_widget.render_html(pts, Path(args.ledger_csv).stem, args.ppm),
        encoding="utf-8")  # HTML carries non-ASCII glyphs (▶/⏸); force UTF-8 on Windows
    print(f"wrote {out}  ({len(pts)} points)")


#: publish's `levels_before_scale` (a ledger levelled on a scale before the evidence scale), said in one line
LEVELS_BEFORE_SCALE = ("older     {n} row(s) were levelled on a scale before the evidence scale: every such "
                       "letter publishes as no level and the row's claim as tentative")

#: publish's `candidate_shown_assigned`, the line its summary leads with: Mascope's
#: tier column, strip, tier filter and roll-ups read the tier Mascope derives, not peaky's
CANDIDATE_SHOWN_ASSIGNED = ("note       {n} row(s) peaky holds Candidate will show as Mascope 'assigned' "
                            "(Mascope derives its own tier); peaky's verdict is the 'engine tier' "
                            "column / the tier_disagrees filter")

#: publish-batch's line for the merged rows it held back (the batch import carries no verdict)
BATCH_HELD_BACK = ("held back  {n} merged row(s) peaky does not hold Assigned ({tiers}): a batch "
                   "row carries no verdict, so in Mascope they would land indistinguishable "
                   "from Assigned rows; --include-candidates sends them")

#: ...and the warning when --include-candidates sends them anyway
BATCH_CANDIDATES_SENT = ("WARNING    --include-candidates: {n} of the {total} row(s) are not peaky "
                         "Assigned ({tiers}); a batch row carries no verdict, so in Mascope they "
                         "read like Assigned rows")

#: publish-batch's run config counts its claims and old-scale letters over the whole merged
#: ledger, which is no longer the set of rows sent once some are held back
BATCH_LEVELS_OF_MERGED = ("           (that count and the run config's claims tally are over the whole "
                          "merged ledger of {total} row(s), not only the {sent} sent)")


def cmd_publish(args) -> None:
    """Publish a finished ledger into Mascope's peak-assignment run ledger.

    The translation is the interesting half and it runs offline, so --dry-run
    (with an explicit --intensity) is a complete check of everything except the
    two rules that genuinely need the server: that every peak belongs to this
    sample, and that no other run is in flight for it."""
    import pandas as pd

    from peaky.io import publish as P

    led = pd.read_csv(args.ledger_csv)

    sample_id = args.sample_id
    if not sample_id:
        ids = sorted({str(s) for s in led.get("sample_item_id", pd.Series(dtype=str))
                      .dropna().unique()})
        if len(ids) != 1:
            sys.exit(
                "Could not tell which sample this ledger belongs to "
                f"({len(ids)} sample_item_id value(s) in the file). "
                "An import targets exactly one sample -- pass --sample-id, or "
                "publish a per-sample ledger rather than a merged one.")
        sample_id = ids[0]

    manifest = None
    mpath = args.manifest
    if mpath is None:
        guess = Path(str(args.ledger_csv).replace("_ledger.csv", "_manifest.json"))
        if guess.exists() and guess != Path(args.ledger_csv):
            mpath = str(guess)
        else:
            # A batch run's per-sample ledger sits in per_file/ and its manifest
            # is the run's own, at the run root. Without it the published run
            # loses everything the manifest carries - the module versions its
            # engine version is built from, the commit, the sample's scoring -
            # and a batch publish then records less than a single-sample one.
            batch = Path(args.ledger_csv).resolve().parent.parent / "run_manifest.json"
            mpath = str(batch) if batch.exists() else None
    if mpath:
        # peaky writes the manifest with the stdlib encoder, which emits bare
        # NaN; that is not valid JSON, so parse permissively and sanitize.
        manifest = json.loads(Path(mpath).read_text(encoding="utf-8"),
                              parse_constant=lambda _c: None)
        print(f"[publish] config from {mpath}")

    bands = P.normalize_bands({"assigned": args.assigned_band,
                               "candidate": args.candidate_band})

    client = None
    mechanism_ids = None
    if args.intensity in ("height", "area"):
        intensity, kind = args.intensity, "declared"
    else:
        _require_creds()
        from peaky.io import io_mascope
        client = io_mascope.connect(workspace=args.workspace)
        intensity, kind = P.intensity_column_for(client.samples.get(sample_id))
    print(f"[publish] intensity column '{intensity}' ({kind})")

    if args.resolve_mechanisms:
        if client is None:
            _require_creds()
            from peaky.io import io_mascope
            client = io_mascope.connect(workspace=args.workspace)
        from peaky.io import io_mascope
        adducts = sorted({str(a) for a in led.get("adduct", pd.Series(dtype=str))
                          .dropna().unique()})
        # a profile-only channel ([M]-.) resolves only on a run whose profile opened it
        names = P.mechanism_names(adducts, profile_channels=P.profile_channels_of(manifest))
        by_name = io_mascope.resolve_mechanism_ids(client, list(names))
        mechanism_ids = {names[n]: i for n, i in by_name.items()}
        print(f"[publish] resolved {len(mechanism_ids)}/{len(adducts)} adduct(s) "
              "to ionization-mechanism ids")

    rows, summary = P.build_rows(led, intensity_column=intensity, bands=bands,
                                 mechanism_ids=mechanism_ids)

    print()
    if summary["candidate_shown_assigned"]:
        print(CANDIDATE_SHOWN_ASSIGNED.format(n=summary["candidate_shown_assigned"]))
    print(f"sample     {sample_id}")
    print(f"bands      assigned >= {bands['assigned']}, candidate >= {bands['candidate']}"
          "  (evidence scale = fit x plausibility)")
    print(f"rows       {summary['rows']} of {len(led)} ledger row(s)")
    print(f"by role    {summary['by_role']}")
    # peaky's own verdict is what gets published; Mascope's tier is derived
    # server-side, so the second line is a preview of what will land, not input.
    print(f"peaky tier {summary['by_engine_tier'] or '(peaky tiered no rows)'}")
    print(f"mascope    {summary['by_predicted_tier']}  (predicted, derived server-side)")
    if summary["engine_tier_disagreements"]:
        print(f"disagree   {summary['engine_tier_disagreements']} row(s) where peaky's "
              "tier differs from the one Mascope will derive -- the rows worth "
              "comparing, filterable in the app with tier_disagrees")
    if summary.get("resolved_mechanisms"):
        print(f"ionization {summary['resolved_mechanisms']} row(s) carry a mechanism "
              "id -- the fit view needs one, and it is part of a verification's identity")
    if summary.get("levels_before_scale"):
        print(LEVELS_BEFORE_SCALE.format(n=summary["levels_before_scale"]))
    for label, key in (("skipped synthetic", "dropped_synthetic"),
                       ("skipped incomplete", "dropped_incomplete"),
                       ("iso formulas inherited", "inherited_formulas")):
        if summary[key]:
            print(f"{label:<10} {summary[key]}")
    if summary["unknown_roles"]:
        print(f"UNKNOWN ROLES (skipped): {summary['unknown_roles']}")
    if summary["reserved_provenance_dropped"]:
        print("note       dropped reserved provenance key(s) "
              f"{', '.join(summary['reserved_provenance_dropped'])} -- the server "
              "presents those as its own judgement; peaky's numbers ride in "
              "provenance.engine_provenance")
    if not summary["exact_plausibility"]:
        print(f"\nNote: {P.PLAUSIBILITY_UNAVAILABLE_NOTE}")

    problems = P.validate_rows(rows)
    if summary["oversized"]:
        problems.append("value(s) longer than the column: "
                        + ", ".join(summary["oversized"][:5]))
    if problems:
        print("\nThis ledger cannot be published as it stands:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    calibration = P.build_calibration(manifest, note=args.calibration_note)
    # What scored this sample. From the run's own manifest where it recorded one;
    # otherwise measured again from the sample, which is the same computation on
    # the same cached peaks - a published reference run that cannot say what
    # width it was judged at is not comparable with anything.
    scoring_block = P.pattern_scoring_of(manifest, sample_id)
    if scoring_block is None and client is not None:
        try:
            from peaky.io import io_mascope
            scoring_block = io_mascope.scoring_snapshot(client, sample_id)
            print("[publish] pattern_scoring measured from the sample "
                  "(the run's manifest predates it)")
        except Exception as exc:  # noqa: BLE001 - provenance must not fail a publish
            print(f"[publish] pattern_scoring unavailable: {exc}")
    if scoring_block:
        print(f"scoring    sigma={scoring_block['sigma_ppm']} ppm "
              f"mu={scoring_block['mu_ppm']} ppm "
              f"({scoring_block['sigma_source']}, "
              f"{scoring_block['fitted_anchors']} anchors), "
              f"window {scoring_block['mz_tolerance_ppm']} ppm, "
              f"score v{scoring_block['score_version']}")
    config = P.build_config(manifest, pattern_scoring=scoring_block)
    version = args.engine_version or P.engine_version(manifest)

    if args.dry_run:
        print(f"\n[dry-run] nothing sent. engine_version {version}")
        if args.out:
            Path(args.out).write_text(json.dumps(
                {"engine": P.ENGINE, "engine_version": version, "tier_bands": bands,
                 "calibration": calibration, "config": config, "rows": rows},
                indent=2, default=str), encoding="utf-8")
            print(f"[dry-run] wrote the payload to {args.out}")
        return

    if client is None:
        _require_creds()
        from peaky.io import io_mascope
        client = io_mascope.connect(workspace=args.workspace)

    state = P.publish(client, sample_id, rows, tier_bands=bands,
                      calibration=calibration, config=config, version=version,
                      import_id=args.import_id, max_rows=args.max_rows)
    print(f"\npublished run {state['peak_assignment_run_id']} "
          f"({state['rows']} rows, {state['run_status']})")
    print("It is now the sample's latest completed run: the app's run selector "
          "shows it under the 'peaky' engine badge.")


def cmd_publish_batch(args) -> None:
    """Publish a `peaky batch` run's merged ledger onto Mascope's BATCH ledger,
    as a batch run of its own.

    The per-sample publish lands one file's ledger as that sample's run; this
    lands the batch's merged result - one identity per m/z - on the batch peaks
    themselves. The server matches each row to the nearest batch peak and then
    MEASURES the formula against every sample that holds the peak, so what the
    ledger shows is Mascope's own fit of peaky's formula, under peaky's name.
    peaky's tiers, scores and jitter stay in the run directory - no verdict
    travels with a row - so only the merged rows peaky holds Assigned are sent
    unless --include-candidates; --dry-run is a complete check of the
    translation."""
    import pandas as pd

    from peaky.io import publish as P

    # a run that applied a band-step frame comes back on the server's axis per
    # source item; a row whose sources disagree by more than half the match
    # tolerance is said here before anything is sent
    loaded = P.load_batch_run(args.run_dir, tolerance_ppm=args.tolerance_ppm, log=print)
    merged, summary = loaded["merged"], loaded["summary"]
    if summary:
        print(f"[publish-batch] {summary.get('batch_name')}: {summary.get('n_files')} "
              f"file(s), reagent {summary.get('reagent')}, "
              f"{summary.get('merged_M0')} merged M0")
    else:
        print("[publish-batch] no batch_summary.json beside the ledger; the run "
              "publishes without peaky's record of its parameters")

    client = None
    mechanism_ids = None
    if args.resolve_mechanisms:
        _require_creds()
        from peaky.io import io_mascope
        client = io_mascope.connect(workspace=args.workspace)
        adducts = sorted({str(a) for a in merged.get("adduct", pd.Series(dtype=str))
                          .dropna().unique()})
        # a profile-only channel ([M]-.) resolves only on a run whose profile opened it
        names = P.mechanism_names(adducts, profile_channels=P.profile_channels_of(summary))
        by_name = io_mascope.resolve_mechanism_ids(client, list(names))
        mechanism_ids = {names[n]: i for n, i in by_name.items()}
        print(f"[publish-batch] resolved {len(mechanism_ids)}/{len(adducts)} adduct(s) "
              "to ionization-mechanism ids")

    try:
        rows, rs = P.build_batch_rows(merged, mechanism_ids=mechanism_ids,
                                      ion_formulas=loaded["ion_formulas"],
                                      include_candidates=args.include_candidates)
    except P.PublishError as exc:
        sys.exit(f"Cannot publish this run: {exc}.")
    print(f"\nrows       {rs['rows']} of {len(merged)} merged row(s)")
    if rs["held_back"]:
        print(BATCH_HELD_BACK.format(
            n=sum(rs["held_back"].values()),
            tiers=", ".join(f"{t} {n}" for t, n in sorted(rs["held_back"].items()))))
    not_assigned = {t: n for t, n in rs["by_tier"].items()
                    if P.ENGINE_TIER_MAP.get(t.lower()) != P.TIER_ASSIGNED}
    if not_assigned:
        print(BATCH_CANDIDATES_SENT.format(
            n=sum(not_assigned.values()), total=rs["rows"],
            tiers=", ".join(f"{t} {n}" for t, n in sorted(not_assigned.items()))))
    if rs["dropped_no_formula"]:
        print(f"skipped    {rs['dropped_no_formula']} row(s) without a formula")
    print(f"ionization {rs['resolved_mechanisms']} row(s) carry a mechanism id -- the "
          "server measures a row through its mechanism, so a row without one is "
          "counted as unmeasurable rather than assigned")
    if rs["unresolved_adducts"]:
        print(f"unresolved {rs['unresolved_adducts']}")
    if rs["derived_ion_formulas"]:
        print(f"ion formulas derived from neutral + adduct: {rs['derived_ion_formulas']}")
    if not rows:
        if rs["held_back"]:
            sys.exit("Nothing to publish: no merged row with a formula is Assigned "
                     "(--include-candidates sends the others).")
        sys.exit("Nothing to publish: no merged row carries a formula.")

    version = args.engine_version or P.engine_version(None)
    config = P.batch_config(summary, merged=merged, published_tiers=rs["by_tier"])
    if config.get("levels_before_scale"):
        print(LEVELS_BEFORE_SCALE.format(n=config["levels_before_scale"]))
        if rs["held_back"]:
            print(BATCH_LEVELS_OF_MERGED.format(sent=rs["rows"], total=len(merged)))

    if args.dry_run:
        print(f"\n[dry-run] nothing sent. engine_version {version}, "
              f"tolerance {args.tolerance_ppm} ppm")
        if args.out:
            Path(args.out).write_text(json.dumps(
                {"engine": P.ENGINE, "engine_version": version, "config": config,
                 "mz_tolerance_ppm": args.tolerance_ppm, "rows": rows},
                indent=2, default=str), encoding="utf-8")
            print(f"[dry-run] wrote the payload to {args.out}")
        return

    if client is None:
        _require_creds()
        from peaky.io import io_mascope
        client = io_mascope.connect(workspace=args.workspace)

    batch_id = args.batch_id
    if not batch_id:
        sample_ids = list((summary or {}).get("sample_ids") or [])
        if not sample_ids:
            sys.exit("Could not tell which batch this run belongs to (no sample_ids "
                     "in batch_summary.json) -- pass --batch-id.")
        sample = client.samples.get(sample_ids[0]) or {}
        batch_id = sample.get("sample_batch_id")
        if not batch_id:
            sys.exit(f"Sample {sample_ids[0]} carries no batch on the server -- "
                     "pass --batch-id.")
        print(f"[publish-batch] batch {batch_id} (from the run's first sample)")

    run = P.publish_batch(client, batch_id, rows, version=version, config=config,
                          tolerance_ppm=args.tolerance_ppm, wait=not args.no_wait)
    status = run.get("status")
    print(f"\nbatch run {run.get('batch_peak_run_id')}: {status}")
    if status == "completed":
        s = run.get("summary") or {}
        print(f"  {s.get('anchors_matched')} of {s.get('rows')} row(s) landed on a batch "
              f"peak; {s.get('members_measured')} member peak(s) across "
              f"{s.get('samples_rescored')} sample(s) measured against them")
        if s.get("rows_skipped_by_reason"):
            print(f"  skipped by reason: {s['rows_skipped_by_reason']}")
        print("It is now the batch's current run: the Batch peaks pane's run selector "
              "shows it under the 'peaky' engine badge, with the ledger as it was "
              "under the previous run.")
    elif status == "failed":
        sys.exit(f"  the server marked the run failed: {run.get('error')}")
    else:
        print("  still running server-side; the batch's run selector shows it when "
              "it completes")


# --------------------------------------------------------------------------- #
# parser + entry point
# --------------------------------------------------------------------------- #
def cmd_lists(args) -> None:
    """`peaky lists lock|verify|show|import`: the reference-list snapshots and their
    lock (peaky.lists). No credentials: none of these talks to Mascope, and only
    `import` (without --from-file) talks to the network at all."""
    from peaky.assignment import reflists as RL
    from peaky.lists import lock as LK
    verb = args.verb
    if verb == "lock":
        d = os.path.expanduser(args.dir) if args.dir else RL._DIR
        lock = LK.relock_directory(d)
        p = LK.write_lock(d, lock)
        for lid, e in lock["lists"].items():
            print(f"  {lid:40s} {e['version']:18s} sha256 {e['sha256'][:12]}  {e['file']}")
        print(f"[lists] {len(lock['lists'])} list(s) pinned -> {p}")
        return
    if verb == "verify":
        try:
            cat = (RL.load_catalog(os.path.expanduser(args.dir)) if args.dir else RL.load_catalog())
        except (LK.SnapshotIntegrityError, ValueError) as e:
            sys.exit(f"[lists] FAIL {e}")
        for lid, L in sorted(cat.items()):
            print(f"  {lid:40s} {L.data_version:18s} sha256 {L.sha256[:12]}  "
                  f"{'pinned' if L.pinned else 'UNPINNED'}  v{L.schema_version}  {L.directory}")
        print(f"[lists] OK: {len(cat)} list(s), {sum(1 for L in cat.values() if L.pinned)} pinned")
        return
    if verb == "show":
        cat = RL.load_catalog(verify=False)
        L = cat.get(args.id)
        if L is None:
            sys.exit(f"[lists] no list {args.id!r}; known: {sorted(cat)}")
        info = {"id": L.id, "label": L.label, "version": L.data_version, "schema_version": L.schema_version,
                "roles": list(L.effective_roles), "family_scope": L.family_scope, "pinned": L.pinned,
                "sha256": L.sha256, "file": os.path.join(L.directory, L.source_file),
                "n_formulas": len(L.formulas), "n_radicals": len(L.radicals), "n_skipped": len(L.skipped),
                "always_active": L.always_active, "applies_to_contexts": list(L.applies_to_contexts),
                "source": L.source, "importer": L.importer}
        print(json.dumps(info, indent=2, default=str))
        return
    if verb == "import":
        from peaky.lists.importers import IMPORTERS
        mod = IMPORTERS.get(args.source)
        if mod is None:
            sys.exit(f"[lists] no importer {args.source!r}; known: {sorted(IMPORTERS)}")
        dest = RL._DIR if args.bundle else (os.path.expanduser(args.dest) if args.dest else LK.user_lists_dir())
        out = mod.run(dest_dir=dest, from_file=args.from_file, log=print)
        RL.clear_catalog_cache()
        print(f"[lists] imported -> {out}")
        return
    sys.exit(f"unknown lists verb {verb!r}")


def cmd_curate(args) -> None:
    """Data-curation verbs (create/rename/copy/move workspaces, datasets, batches,
    samples). Every mutation honors --dry-run (preview, sends nothing); deletes
    additionally need --yes. Backed by peaky.io.curate.CurationClient."""
    _require_creds()
    from peaky.io import curate as CU

    c = CU.CurationClient.from_env(dry_run=args.dry_run,
                                   cookie=getattr(args, "cookie", None))
    verb = args.verb

    if verb == "tree":
        wsdf = c.list_workspaces()
        if args.workspace:
            wsdf = wsdf[wsdf["workspace_id"] == c.resolve_workspace_id(args.workspace)]
        for _, w in wsdf.iterrows():
            print(f"▸ {w['workspace_name']}  [{w['workspace_id']}]")
            for _, d in c.list_datasets(w["workspace_id"]).iterrows():
                print(f"    · {d['dataset_name']}  [{d['dataset_id']}]")
                if args.deep:
                    for _, b in c.list_batches(d["dataset_id"]).iterrows():
                        pol = b.get("polarity", "")
                        print(f"        - {b['sample_batch_name']} ({pol})  "
                              f"[{b['sample_batch_id']}]")
        return

    if verb == "new-workspace":
        r = c.create_workspace(args.name, args.desc or "")
    elif verb == "new-dataset":
        wid = c.resolve_workspace_id(args.workspace)
        r = c.create_dataset(wid, args.name, args.desc or "")
    elif verb == "new-batch":
        did = c.resolve_dataset_id(args.workspace, args.dataset)
        r = c.create_batch(did, args.name, args.polarity, args.desc or "")
    elif verb == "copy-batch":
        did = c.resolve_dataset_id(args.workspace, args.dataset)
        bid = c.resolve_batch_id(did, args.batch)
        to_did = c.resolve_dataset_id(args.to_workspace or args.workspace,
                                      args.to_dataset)
        r = c.copy_batch(bid, to_did, name=args.name, description=args.desc or "")
    elif verb in ("copy-samples", "move-samples"):
        to_did = c.resolve_dataset_id(args.to_workspace, args.to_dataset)
        to_bid = c.resolve_batch_id(to_did, args.to_batch)
        fn = c.copy_samples if verb == "copy-samples" else c.move_samples
        r = fn(args.sample_ids, to_bid)
    elif verb == "rename":
        r = _curate_rename(c, args)
    elif verb == "delete-batch":
        did = c.resolve_dataset_id(args.workspace, args.dataset)
        bid = c.resolve_batch_id(did, args.batch)
        r = c.delete_batch(bid, confirm=args.yes)
    else:
        sys.exit(f"unknown curate verb {verb!r}")

    print(c.summary())
    if not args.dry_run and isinstance(r, dict) and not r.get("_planned"):
        print(f"server -> {r}")
    if args.dry_run:
        print("\n(--dry-run: nothing was sent. Re-run without --dry-run to apply.)")


def _curate_rename(c, args):
    if args.kind == "workspace":
        return c.update_workspace(c.resolve_workspace_id(args.target),
                                  name=args.name, description=args.desc)
    if args.kind == "dataset":
        wid = c.resolve_workspace_id(args.workspace)
        did = c._resolve(c.list_datasets(wid), args.target, id_col="dataset_id",
                         name_col="dataset_name", kind="dataset")
        return c.update_dataset(wid, did, name=args.name, description=args.desc)
    did = c.resolve_dataset_id(args.workspace, args.dataset)
    bid = c.resolve_batch_id(did, args.target)
    return c.update_batch(bid, name=args.name, description=args.desc)


#: The widest `ms2 analyze --rival-ppm` (`arbitrate.RIVAL_PPM_MAX`; the parser
#: is built without importing the MS2 modules, and a test pins the two).
AR_RIVAL_PPM_MAX = 50.0

#: `ms2 analyze` prints the windows no named ion matches one by one up to this
#: many; beyond it they are summed up in one line (their notes stay in the manifest).
MS2_ANALYZE_UNNAMED_SHOWN = 5

#: What `peaky ms2 list` prints (the --out CSV carries every inventory column).
MS2_LIST_SHOWN = ("sample_id", "name", "ms2_scans", "n_parents", "n_spectra", "nce",
                  "energy_resolved", "status")


def cmd_ms2(args) -> None:
    """MS2 from Mascope (peaky/ms2/sources.py, peaky/ms2/scans.py): `list` (one
    inventory row per sample), `extract` (per-sample or per-file tables +
    manifest) and `files` (an instrument's raw files), read-only; and
    `analyze` (peaky/ms2/analyze.py), which reads an `extract` folder and asks
    Mascope nothing."""
    if args.ms2_verb == "list":
        _ms2_list(args)
    elif args.ms2_verb == "extract":
        _ms2_extract(args)
    elif args.ms2_verb == "files":
        _ms2_files(args)
    elif args.ms2_verb == "analyze":
        _ms2_analyze(args)
    else:
        sys.exit(f"unknown ms2 verb {args.ms2_verb!r}")


#: The requests `ms2 list` sends per sample, said wherever its cap is.
MS2_LIST_REQUESTS = ("one summary request per sample, sequential (plus the sample's record "
                     "with --sample-id, and its centroids when the server refuses its summary)")


#: The hints of the two sample errors `_friendly_hint` would misread (a 403, a 504).
MS2_API_403_HINT = ("the server refuses this sample: an unknown or stale id (ids change when a "
                    "batch is re-created) or one your token may not read -- re-list the ids with "
                    "`peaky list samples`")
MS2_COMPUTE_TIMEOUT_HINT = ("the server timed out computing this sample's averaged spectra (a "
                            "large file?); every request recomputes them from scratch, and the "
                            "SDK has already sent this one up to four times")
#: The hints of a RAW FILE's (`--file`, `ms2 files --check`) unknown or
#: unreadable id: its ids come from the file listing, not from `peaky list`.
MS2_FILE_RELIST = "list the raw-file ids with `peaky ms2 files --instrument NAME --since ISO`"
MS2_FILE_403_HINT = ("the server refuses this raw file: an unknown id, or one your token may not "
                     "read -- " + MS2_FILE_RELIST)
MS2_FILE_404_HINT = "no such raw file on this server -- " + MS2_FILE_RELIST
#: The HTTP statuses whose generic hint (`_friendly_hint`) `_ms2_hint` gives.
_MS2_STATUS_HINTED = (401, 403, 404)


def _ms2_hint(exc: Exception, text: str, IO, *, raw_file: bool = False) -> str | None:
    """The hint for one sample's (or, `raw_file`, one raw file's) failure,
    chosen by its HTTP status when it has one and never by the digits of its
    message: a 500's '(ref: <8 hex>)' and a sample id can spell '401', '403' or
    '404'. Without a status (a connection failure) only the message's words
    are read, its numbers masked (urllib3 quotes a memory address, '0x...').
    A raw file's unknown id points to the file listing (`ms2 files`), never to
    the sample listing."""
    status = getattr(exc, "status_code", None)
    if IO.is_api_403(exc):
        return MS2_FILE_403_HINT if raw_file else MS2_API_403_HINT
    if raw_file and status == 404:
        return MS2_FILE_404_HINT
    if IO.is_ms2_compute_timeout(exc):
        return MS2_COMPUTE_TIMEOUT_HINT
    if status is not None:
        return _friendly_hint(str(status)) if status in _MS2_STATUS_HINTED else None
    return _friendly_hint(re.sub(r"\d", "#", f"{type(exc).__name__}: {text}"))


def _ms2_failure(sid: str, exc: Exception, IO, *, raw_file: bool = False) -> bool:
    """Print one sample's (`raw_file`: one raw file's) failure; True when the
    loop should go on. An error about the sample (`is_sample_error`: an HTTP
    400 / 404 / 500 answer, the API's own 403 for an unknown or stale id, the
    MS2 compute timeout, an unreadable payload) is that sample's; anything
    else (auth, WAF, gateway, connection) would fail every next sample too,
    and asking on only extends a WAF block -- the loop stops there. The
    message is printed without its URL; the hint goes by the status
    (`_ms2_hint`)."""
    text = IO.server_error_text(exc)
    hint = _ms2_hint(exc, text, IO, raw_file=raw_file)
    print(f"[ms2] {sid}: error: {type(exc).__name__}: {text}" + (f" ({hint})" if hint else ""))
    return IO.is_sample_error(exc)


def _ms2_list(args) -> None:
    _require_creds()
    from peaky.io import io_mascope as IO
    from peaky.ms2 import sources as SRC

    if args.dataset and not args.batch:
        sys.exit("--dataset goes with --batch (a --sample-id is addressed directly)")
    client = IO.connect()
    if args.batch:
        sl = IO.fetch_batch_samples(client, args.batch, dataset=args.dataset)
        todo = [(str(r["sample_item_id"]), r) for _, r in sl.iterrows()]
        what = f"batch {args.batch!r}"
    else:
        todo = [(sid, None) for sid in args.sample_id]
        what = "the given samples"
    if len(todo) > args.max_samples:
        # back-to-back requests: a long burst is what trips the server's WAF
        # (and a block outlasts the listing)
        sys.exit(f"{what} holds {len(todo)} samples, above --max-samples "
                 f"{args.max_samples}: raise it to list them all ({MS2_LIST_REQUESTS}), "
                 "or list a subset with --sample-id")
    print(f"[ms2] reading {len(todo)} MS2 summar{'y' if len(todo) == 1 else 'ies'} "
          f"of {what}, one at a time")
    rows, failed, stopped = [], [], False
    for sid, row in todo:
        try:
            rows.append(SRC.list_sample(client, sid, sample_row=row))
        except Exception as exc:                 # noqa: BLE001 -- one sample's row
            rows.append(SRC.error_row(sid, exc, sample_row=row))
            failed.append(sid)
            if not _ms2_failure(sid, exc, IO):
                stopped = True
                break
    df = SRC.inventory_frame(rows)
    shown = df[list(MS2_LIST_SHOWN)]
    print(shown.to_string(index=False) if len(df) else "(no samples)")
    for r in rows:
        if r["note"]:
            print(f"  {r['sample_id']}: {r['note']}")
    if args.out:
        out = os.path.expanduser(args.out)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        df.to_csv(out, index=False)
        print(f"[ms2] wrote {out}")
    _ms2_exit(failed, stopped, len(todo), len(rows))


def _ms2_exit(failed: list, stopped: bool, n_todo: int, n_done: int, *,
              what: str = "sample(s)") -> None:
    """Exit 1 after a loop in which samples (`what`: or raw files) failed
    (their rows / folders say why; the others are written)."""
    if stopped:
        sys.exit(f"[ms2] stopped at {failed[-1]}: the server or the connection failed, so "
                 f"{n_todo - n_done} later {what} were not asked; re-run them later")
    if failed:
        sys.exit(f"[ms2] {len(failed)} of {n_todo} {what} could not be read: "
                 + ", ".join(failed))


#: The raw `/metadata` payload `--save-metadata` keeps beside the tables (as
#: the server answered it: `--metadata-json` reads it back, no server asked).
MS2_METADATA_FILE = "ms2_file_metadata.json"
#: The flags only a raw file's extraction (`--file`) reads.
_MS2_FILE_FLAGS = (("--inclusion-list", "inclusion_list"), ("--polarity", "polarity"),
                   ("--metadata-json", "metadata_json"), ("--no-rule-check", "no_rule_check"))


def _bad_id(x: str) -> bool:
    """An id names its own output folder: no path, no '.', '..', ''."""
    return x in ("", ".", "..") or Path(x).name != x or "\\" in x


def _ms2_extract_checks(args) -> list:
    """Every argument of `ms2 extract` checked before any request and before
    anything is written; -> the inclusion lists, read (named by their file)."""
    import math as _m
    file_mode = bool(args.file)
    # finite too: 'inf' parses as a float, and a --file run would fetch (and
    # keep) every payload before the extraction refused it
    if args.iso_width is not None and not (_m.isfinite(args.iso_width) and args.iso_width > 0):
        sys.exit(f"--iso-width must be a positive width in Da, got {args.iso_width}")
    if not (_m.isfinite(args.noise_threshold) and args.noise_threshold >= 0):
        sys.exit(f"--noise-threshold must be >= 0 and finite, got {args.noise_threshold}")
    if args.ms1_ppm < 1:
        sys.exit(f"--ms1-ppm must be a positive integer, got {args.ms1_ppm}")
    for x in (args.file or args.sample_id):      # each id names its own output folder
        if _bad_id(x):
            sys.exit(f"--file {x!r} is not a file id" if file_mode
                     else f"--sample-id {x!r} is not a sample id")
    if not file_mode:
        for flag, attr in _MS2_FILE_FLAGS:
            if getattr(args, attr):
                sys.exit(f"{flag} goes with --file (a raw file's MS2, rebuilt per scan)")
        if args.save_metadata and not args.per_scan:
            sys.exit("--save-metadata goes with --file or --per-scan (the per-scan metadata)")
        return []
    if args.per_scan:
        sys.exit("--per-scan goes with --sample-id: a --file extraction is per scan already")
    if args.metadata_json and len(args.file) > 1:
        sys.exit("--metadata-json holds ONE file's payload: give one --file")
    if args.metadata_json and args.save_metadata:
        sys.exit("--save-metadata keeps a payload asked of the server; --metadata-json reads one "
                 "already kept")
    from peaky.ms2 import scans as SC
    from peaky.reporting import provenance as PV
    lists = []
    for path in args.inclusion_list or []:
        try:
            f = SC.read_inclusion_list(path)
            # the manifest names the list by its content (sha1, size), as the payload
            full = os.path.expanduser(path)
            f.attrs.update(name=os.path.basename(path), sha1=PV.sha1_file(full),
                           bytes=int(os.path.getsize(full)))
        except (OSError, ValueError) as exc:
            sys.exit(f"[ms2] --inclusion-list {path}: {exc}")
        lists.append(f)
    return lists


def _ms2_extract(args) -> None:
    lists = _ms2_extract_checks(args)
    from peaky.io import io_mascope as IO
    from peaky.ms2 import sources as SRC

    if args.file:
        _ms2_extract_files(args, lists)
        return
    _require_creds()
    client = IO.connect()
    base = Path(resolve_out_dir(args.out_dir)) / "ms2"
    failed, stopped, done = [], False, 0
    for sid in args.sample_id:
        done += 1
        out = base / sid
        extra: dict = {}

        def keep(meta, _out=out, _extra=extra):
            _extra.update(_save_metadata(meta, _out))
        try:
            res = SRC.extract_sample(client, sid, noise_threshold=args.noise_threshold,
                                     ms1_ppm=args.ms1_ppm, iso_width=args.iso_width,
                                     with_window=not args.no_window, per_scan=args.per_scan,
                                     on_metadata=keep if args.save_metadata else None)
        except Exception as exc:                 # noqa: BLE001 -- that sample's failure
            failed.append(sid)
            if not _ms2_failure(sid, exc, IO):
                stopped = True
                break
            continue
        _write_ms2_outputs(res, out, extra=extra)
        row = res.row
        n_spec = int(row["n_spectra"])
        mode = ((" (energy-resolved)" if row["energy_resolved"] else " (energy-averaged)")
                if n_spec else "")
        win = (f"{len(res.window)} window rows" if len(res.window)
               else "no window inventory")
        print(f"[ms2] {sid}: {row['status']}; {n_spec} spectra over {row['n_parents']} "
              f"parents{mode}, {len(res.spectra)} peaks; {win} -> {out}")
        if res.per_scan is not None and "skipped" not in res.per_scan:
            ps = res.per_scan
            print(f"  per-scan: {ps['scans']} scans ({ps['header_rows']} with a trailer row), "
                  f"{ps['ms2_scans_mapped']} MS2 scans named by the spectra's time series, "
                  f"{len(res.scan_peaks)} scan-peak rows; scans with no trailer row in no group: "
                  f"{ps['headerless_in_no_group']}"
                  + (f" ({ps['headerless_in_no_group_scans']})"
                     if ps["headerless_in_no_group"] else ""))
        for note in ([row["note"]] if row["note"] else []) + res.notes:
            print(f"  note: {note}")
    _ms2_exit(failed, stopped, len(args.sample_id), done)


def _save_metadata(meta: dict, out: Path) -> dict:
    """Write the `/metadata` payload into the extraction's folder ->
    {file name: sha1} for its manifest."""
    from peaky.reporting import provenance as PV
    out.mkdir(parents=True, exist_ok=True)
    path = out / MS2_METADATA_FILE
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    return {MS2_METADATA_FILE: PV.sha1_file(str(path))}


def _mapping_line(res) -> str:
    """One console line on how a raw file's scans were mapped."""
    from peaky.ms2 import scans as SC

    m = res.per_scan["mapping"]
    f, inf, rule = m["filters"], m.get("inference") or {}, m["rule"]
    parts = [f"filters readable: {f['filters_readable']} ({f['filters_ok']} of "
             f"{f['header_rows']} agree with their trailers)",
             "precursors: " + (", ".join(f"{k} {n}" for k, n in m["precursor_sources"].items())
                               or "none")]
    fixed = sorted(int(e) for e, v in (rule.get("experiments") or {}).items()
                   if v == SC.RULE_FIXED)
    if rule.get("applies"):
        parts.append("scan range follows the precursor"
                     + (f" (max residual {rule['max_residual_mda']:.3g} mDa over "
                        f"{rule['n_events']} events)" if rule.get("max_residual_mda") is not None
                        else "")
                     + (", except in experiment(s) " + ", ".join(map(str, fixed))
                        + " (a fixed range)" if fixed else ""))
    else:
        parts.append("scan range: a fixed range in experiment(s) " + ", ".join(map(str, fixed))
                     if fixed else "one scan range for every event")
    if inf.get("headerless"):
        parts.append(f"{inf['headerless']} scans with no trailer row: {inf['inferred']} placed by "
                     f"the scan cycle, {inf['unassigned']} unassigned")
    return "; ".join(parts)


def _ms2_extract_files(args, lists: list) -> None:
    """`ms2 extract --file ID ...`: each raw file's `/metadata` (asked, or read
    from --metadata-json: then no server and no credentials) -> its MS2 rebuilt
    scan by scan (sources.extract_file). A file whose scans cannot be mapped
    as asked (a list that does not fit the method, no precursor source, an
    unknown polarity) fails alone, with the reason; its payload, when
    --save-metadata kept it, stays for a re-run with --metadata-json."""
    from peaky.io import io_mascope as IO
    from peaky.ms2 import sources as SRC

    from peaky.reporting import provenance as PV

    meta_given, given = None, None
    if args.metadata_json:
        path = Path(os.path.expanduser(args.metadata_json))
        try:
            with open(path, encoding="utf-8") as fh:
                meta_given = json.load(fh)
        except (OSError, ValueError) as exc:
            sys.exit(f"[ms2] --metadata-json {args.metadata_json}: {exc}")
        # the run's input, for its manifest: which payload, offline
        given = {"name": path.name, "sha1": PV.sha1_file(str(path)),
                 "bytes": path.stat().st_size, "offline": True}
        client = None
    else:
        _require_creds()
        client = IO.connect()
    base = Path(resolve_out_dir(args.out_dir)) / "ms2"
    failed, stopped, done = [], False, 0
    for fid in args.file:
        done += 1
        out = base / fid
        try:
            meta = meta_given if meta_given is not None else IO.fetch_file_metadata(client, fid)
        except Exception as exc:                 # noqa: BLE001 -- that file's failure
            failed.append(fid)
            if not _ms2_failure(fid, exc, IO, raw_file=True):
                stopped = True
                break
            continue
        extra = _save_metadata(meta, out) if args.save_metadata else {}
        if given is not None and path.resolve() == (out / MS2_METADATA_FILE).resolve():
            extra = {MS2_METADATA_FILE: given["sha1"]}      # the folder's own payload, read
        try:
            res = SRC.extract_file(None, fid, metadata=meta, inclusion_lists=lists,
                                   polarity=args.polarity, noise_threshold=args.noise_threshold,
                                   iso_width=args.iso_width, with_window=not args.no_window,
                                   rule_check=not args.no_rule_check)
        except ValueError as exc:   # ScanMapError, PolarityUnknown, DualPolarityError, bad payload
            failed.append(fid)
            kept = (f" (its payload is kept in {out / MS2_METADATA_FILE}: re-run with "
                    "--metadata-json)" if extra else "")
            print(f"[ms2] {fid}: cannot extract: {exc}{kept}")
            continue
        if given is not None:
            res.params["metadata_json"] = given
        _write_ms2_outputs(res, out, extra=extra)
        row = res.row
        n_spec = int(row["n_spectra"])
        win = f"{len(res.window)} window rows" if len(res.window) else "no window inventory"
        print(f"[ms2] {fid}: {row['status']}; {n_spec} spectra over {row['n_parents']} parents, "
              f"{len(res.spectra)} peaks (S/N >= {args.noise_threshold:g}, averaged here from "
              f"{res.per_scan['ms2_scans_in_spectra']} MS2 scans); polarity {row['polarity']} "
              f"({res.params['polarity_source']}); {win} -> {out}")
        print(f"  {_mapping_line(res)}")
        for note in ([row["note"]] if row["note"] else []) + res.notes:
            print(f"  note: {note}")
    _ms2_exit(failed, stopped, len(args.file), done, what="raw file(s)")


#: `ms2 files` prints every listed file up to this many; above it, only the
#: files that need a check (the --out CSV always holds every one).
MS2_FILES_SHOWN_MAX = 40
MS2_FILES_SHOWN = ("sample_file_id", "filename", "datetime_utc", "length_s", "polarity",
                   "processing_status", "needs_check")
#: What one read of a raw file's `/metadata` costs -- said wherever one is
#: read (`--per-scan`, `--check`), in these words. Measured on our own files:
#: 89-100 kB per MS1 scan (1300-1500 centroids), 4-6 kB per MS2 scan --
#: 6.7-19.8 MB for 140-434 scans. The whole raw file's, however few of its
#: scans a sample holds.
MS2_METADATA_COST = ("about 0.1 MB per MS1 scan and 5 kB per MS2 scan: 7 to 20 MB for our own "
                     "files of a few hundred scans, hundreds of MB for an hour of MS1 scans")
#: What one `--check` costs, said wherever its cap is.
MS2_CHECK_COST = ("each check reads the file's per-scan metadata, every scan's trailer and "
                  "centroids: " + MS2_METADATA_COST)


def _iso_time(flag: str, value: str):
    """`value` as a UTC timestamp, naive (the listing compares it with the
    files' `datetime_utc`): a naive time is UTC already, one with an offset is
    converted. The caller compares timestamps, never their text."""
    import pandas as pd
    try:
        t = pd.Timestamp(value)
    except (ValueError, TypeError):
        t = pd.NaT
    if pd.isna(t):
        sys.exit(f"{flag} {value!r} is not an ISO date-time (e.g. 2026-09-11T10:00)")
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


#: `--check` without ids checks first the flagged files the server built no
#: sample from (a processing status set and not 'done': a garbled tMS2 file
#: reads 'needs_chemistry'), then the ones it did (a dual-polarity file reads
#: '+-' and 'done', processed into two samples) or that carry no status;
#: within each, the longest first (an MS2 run holds minutes of scans, a short
#: composite or calibration file seconds), the newest among equals. Said
#: wherever the cap leaves some unchecked.
MS2_CHECK_ORDER = ("a processing status other than 'done' first, then the longest, then the "
                   "newest")


def _check_order(rows: list) -> list:
    """`rows` in `MS2_CHECK_ORDER` (a file of unknown length last in its tier;
    a file with no status is in the second tier, as one marked 'done')."""
    from peaky.ms2 import sources as SRC

    def unbuilt(r) -> bool:
        st = str(r.get("processing_status") or "").strip()
        return bool(st) and st != SRC.STATUS_DONE
    newest = sorted(rows, key=lambda r: str(r.get("datetime_utc") or ""), reverse=True)
    return sorted(newest, key=lambda r: (not unbuilt(r),
                                         -(r["length_s"] if r["length_s"] == r["length_s"]
                                           else -1.0)))


def _ms2_files(args) -> None:
    """`ms2 files`: an instrument's raw files in a time range, one row each
    (sources.FILES_COLUMNS); `--check` reads the per-scan metadata of the
    files that need it (sources.needs_check: a polarity that is not one sign,
    a processing status set and other than 'done'; `MS2_CHECK_ORDER`) -- or
    of the files it names, a named file outside the listed range marked so --
    at most --max-check of them, and says what a per-scan extraction of each
    would do (sources.check_file) and the command line for it. An empty
    --instrument is refused (the server would list every instrument), the
    listing's page cap is an error (io_mascope.FileListTruncated), and fewer
    files than the server counts in the range are said."""
    t_since = _iso_time("--since", args.since)
    t_until = _iso_time("--until", args.until) if args.until else None
    if t_until is not None and t_until <= t_since:
        sys.exit(f"--until {args.until} is not after --since {args.since} (both in UTC: "
                 f"{t_until.isoformat()} and {t_since.isoformat()})")
    since = t_since.isoformat()
    until = t_until.isoformat() if t_until is not None else None
    if args.max_check < 0:
        sys.exit(f"--max-check must be >= 0, got {args.max_check}")
    if not str(args.instrument).strip():
        # the server filters by instrument only when one is named: an empty
        # name would list (and check) every instrument's files
        sys.exit(f"--instrument {args.instrument!r} names no instrument: give its name as the "
                 "server lists it (exactly, case included)")
    for x in args.check or []:
        if _bad_id(x):
            sys.exit(f"--check {x!r} is not a file id")
    _require_creds()
    from peaky.io import io_mascope as IO
    from peaky.ms2 import sources as SRC

    client = IO.connect()
    listed: dict = {}
    try:
        recs = IO.fetch_sample_files(client, instrument=args.instrument, since=since, until=until,
                                     report=listed)
    except Exception as exc:                     # noqa: BLE001 -- the one request failed
        hint = _ms2_hint(exc, IO.server_error_text(exc), IO)
        sys.exit(f"[ms2] the file listing failed: {type(exc).__name__}: "
                 f"{IO.server_error_text(exc)}" + (f" ({hint})" if hint else ""))
    rows = [SRC.file_row(r) for r in recs]
    need = [r for r in rows if r["needs_check"]]
    span = f"from {since}" + (f" to {until}" if until else "")
    print(f"[ms2] {len(rows)} raw file(s) of {args.instrument} {span}; {len(need)} need a "
          "per-scan check (a polarity that is not one sign, or a processing status set and "
          f"other than '{SRC.STATUS_DONE}'; a file with no status is not flagged)")
    total = listed.get("server_total")
    if total is not None and total > len(rows):
        print(f"[ms2] note: the server counts {total} file(s) in this range and its pages held "
              f"{len(rows)}: a file recorded while the pages were read shifts the others across "
              "a page edge -- re-run, or give --until")
    if not rows:
        print("  (no file: the instrument's name must be the server's, exactly -- case "
              "included)")
    failed, stopped, todo = [], False, []
    if args.check is not None:
        if args.check:
            by_id = {r["sample_file_id"]: r for r in rows}
            for fid in args.check:
                if fid not in by_id:             # not in this range: checked all the same
                    by_id[fid] = SRC.file_row({"sample_file_id": fid}, listed=False)
                    rows.append(by_id[fid])
                todo.append(by_id[fid])
        else:
            todo = _check_order(need)
        if len(todo) > args.max_check:
            left = todo[args.max_check:]
            todo = todo[:args.max_check]
            print(f"[ms2] checking {len(todo)} of {len(todo) + len(left)} file(s) (--max-check "
                  f"{args.max_check}; {MS2_CHECK_COST}"
                  + (f"; {MS2_CHECK_ORDER}" if not args.check else "") + "); not checked: "
                  + ", ".join(r["sample_file_id"] for r in left))
    done = 0
    for r in todo:
        done += 1
        try:
            meta = IO.fetch_file_metadata(client, r["sample_file_id"])
        except Exception as exc:                 # noqa: BLE001 -- that file's failure
            r["check_note"] = f"error: {type(exc).__name__}: {IO.server_error_text(exc)}"
            failed.append(r["sample_file_id"])
            if not _ms2_failure(r["sample_file_id"], exc, IO, raw_file=True):
                stopped = True
                break
            continue
        try:
            r.update(SRC.check_file(meta, r))
        except ValueError as exc:                # an unreadable payload: that file's
            r["check_note"] = f"error: {exc}"
            failed.append(r["sample_file_id"])
            print(f"[ms2] {r['sample_file_id']}: error: {exc}")
        del meta
    df = SRC.files_frame(rows)
    shown = df if len(df) <= MS2_FILES_SHOWN_MAX else df[df["needs_check"] != ""]
    if len(shown):
        print(shown[list(MS2_FILES_SHOWN)].to_string(index=False))
    if len(shown) < len(df):
        print(f"  ({len(df) - len(shown)} {'more ' if len(shown) else ''}file(s) need no check"
              + ("; every one is in --out)" if args.out else ": --out lists every one)"))
    for r in rows:
        if not r["checked"]:
            continue
        name = f" ({r['filename']})" if r["filename"] else ""
        line = (f"[ms2] check {r['sample_file_id']}{name}: {r['scans']:g} scans "
                f"({r['header_rows']:g} with a trailer row, {r['headerless']:g} without); "
                f"MS2 by trailer {r['ms2_by_trailer']:g}")
        if r["ms2_by_trailer"]:
            line += (f" over {r['events']:g} events, NCE {r['nce'] or '?'}, isolation width "
                     f"{r['isolation_widths'] or '?'}; filters readable: "
                     f"{r['filters_readable']}")
            if r["scan_range_rule"]:
                line += f"; scan range: {r['scan_range_rule']}"
            if r["spectra"] == r["spectra"]:     # not NaN: a mapping without a list ran
                line += (f"; without a list: {r['spectra']:g} spectra ({r['precursors']}), "
                         f"{r['inferred']:g} headerless scans placed, {r['unassigned']:g} "
                         "unassigned")
        print(line)
        if r["command"]:
            print(f"  extract: {r['command']}")
        if r["check_note"]:
            print(f"  note: {r['check_note']}")
    if args.out:
        out = os.path.expanduser(args.out)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        df.to_csv(out, index=False)
        print(f"[ms2] wrote {out}")
    _ms2_exit(failed, stopped, len(todo), done, what="raw file(s)")


#: How `ms2 analyze` prints a NaN bound of an E50 band, by where it lies
#: (`ms2_e50.csv` `e50_lo_censor` / `e50_hi_censor`).
_MS2_BOUND_WHERE = {"below": "below range", "above": "above range", "gap": "in a gap"}


def _ms2_band(r) -> str:
    """An E50 row's 16-84 % band as `ms2 analyze` prints it: a NaN bound by
    the side it lies on, and the band's caveats -- energies about the
    crossing that add no spread (fewer than two scans, or only held peaks:
    their scatter is not in it), zero width
    (`replicates.zero_width`: bounds a few ULP apart are of zero width too)."""
    import math as _m

    from peaky.ms2 import replicates as _RP

    def bound(v, where):
        return f"{v:.2f}" if _m.isfinite(v) else _MS2_BOUND_WHERE.get(where, "n/a")
    lo, hi = r["e50_nce_lo"], r["e50_nce_hi"]
    out = (f"[16-84 %: {bound(lo, r['e50_lo_censor'])} to {bound(hi, r['e50_hi_censor'])}, "
           f"{int(r['boot_n'])} resamples")
    k = int(r["one_scan_bracket"])
    if k > 0:
        verb = "adds" if k == 1 else "add"
        out += f"; {k} of the 2 energies about the crossing {verb} no spread"
    if _RP.zero_width(lo, hi):
        out += "; zero width"
    return out + "]"


def _ms2_adducts(args, ions) -> tuple[dict | None, list]:
    """`ms2 analyze`'s adducts (`channels.assign_adducts`): the --ions CSV's
    'adduct' column, else --adduct, else the --reagent profile's forms; (None,
    []) when none of them is given (no channels, no classes)."""
    from peaky.ms2 import analyze as AN
    from peaky.ms2 import channels as CH
    per_ion = AN.read_ions_adducts(args.ions) if args.ions else {}
    if not (per_ion or args.adduct or args.reagent):
        return None, []
    reagent = None
    if args.reagent:
        if args.reagent.strip().lower() == "auto":
            raise ValueError("--reagent auto reads a peak table, which `ms2 analyze` has none of: "
                             "name the profile (e.g. NH4_15N, Ur, NO3)")
        from peaky.chem import profiles as PR
        reagent = PR.resolve(args.reagent)
    return CH.assign_adducts(list(ions), per_ion, args.adduct, reagent)


def _ms2_rival_line(group: str, a) -> str:
    """One window's arbitration as `ms2 analyze` prints it: the verdict, each
    rival's explained share (and its decoys'), and the rival the other
    tables read."""
    import math as _m

    def pct(v):
        return f"{v:.0%}" if _m.isfinite(v) else "n/a"
    win = str(a["winner"].iloc[0])
    used = next((str(r) for r, x in zip(a["rival"], a["analysed"]) if x), "")
    parts = [f"{r['rival']} {r['verdict']} ({pct(r['explained'])} of the products, decoys "
             f"{pct(r['chance'])}" + (f", {int(r['n_diagnostic'])} diagnostic"
                                       if r["n_diagnostic"] else "") + ")"
             for _, r in a.iterrows()]
    head = f"rivals [{group}]: " + ("" if win else "undecided -- ")
    if not used:
        return head + "; ".join(parts) + "; the tables read none of them (see the notes)"
    return (head + "; ".join(parts) + f"; the tables read {used}"
            + (" (named first)" if used == str(a["rival"].iloc[0]) else " (--pick-supported)"))


def _ms2_analyze(args) -> None:
    """`peaky ms2 analyze`: one `ms2 extract` sample folder -> readings across
    energies, breakdown curves, E50s, fragments (peaky/ms2/analyze.py). Local:
    no credentials, no server."""
    import math as _m
    import statistics

    from peaky.ms2 import analyze as AN
    from peaky.ms2 import arbitrate as AR
    from peaky.ms2 import readings as RD
    from peaky.ms2 import sources as SRC

    for name, v in (("--tol-ppm", args.tol_ppm), ("--tol-mda", args.tol_mda)):
        if not (_m.isfinite(v) and v >= 0):
            sys.exit(f"{name} must be a finite number >= 0, got {v}")
    if not (_m.isfinite(args.gas_mass) and args.gas_mass > 0):
        sys.exit(f"--gas-mass must be a positive mass in Da, got {args.gas_mass}")
    if args.iso_width is not None and not (_m.isfinite(args.iso_width) and args.iso_width > 0):
        sys.exit(f"--iso-width must be a positive width in Da, got {args.iso_width}")
    try:
        if args.k_max is not None:
            RD.gate_mode(args.k_max)
        items = [AN.parse_ion_spec(x) for x in (args.ion or [])]
        groups, rival_notes = [], []
        if args.ions:
            items += AN.read_ions_csv(args.ions)
            groups += AN.read_rival_groups_csv(args.ions)
        named = {f for f, *_ in items}
        for spec in (args.rival or []):
            typed, forms = AR.parse_rival_spec(spec, check_ppm=AN.ION_CHECK_PPM,
                                               check_mda=AN.ION_CHECK_MDA)
            # a rival --ion / --ions already names is that ion (its CSV
            # adduct cell kept), a rival of this group; a formula in two
            # groups is refused below
            both = [f for f in forms if f in named]
            items += [(f, typed, AN.ion_mz(f)) for f in forms if f not in named]
            named |= set(forms)
            # the group is named by its m/z AS TYPED: a format of the number
            # (6 significant digits) named two groups 8 mDa apart above m/z
            # 1000 alike, and dropped the precision typed
            name = spec.partition("=")[0].strip()
            groups.append(AR.RivalGroup(name=name, rivals=tuple(forms), source="--rival"))
            if both:
                rival_notes.append(f"{', '.join(both)} named by --ion / --ions and by --rival "
                                   f"{spec}: one ion, a rival of group {name}")
        ions = AN.collect_ions(items)
        AR.check_groups(groups)
        for g in groups:
            AR.check_group(g, tol_ppm=args.tol_ppm, tol_mda=args.tol_mda,
                           rival_ppm=args.rival_ppm)
        if (args.rival_ppm is not None or args.pick_supported) and not groups:
            raise ValueError("--rival-ppm / --pick-supported need rival formulas: --rival "
                             "MZ=F1,F2 or an --ions CSV 'group' column")
        adducts, adduct_notes = _ms2_adducts(args, ions)
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"[ms2] {exc.args[0] if isinstance(exc, KeyError) else exc}")
    try:
        tables = AN.load_run(args.run_dir)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"[ms2] {exc}")
    if args.mass_offset_ppm is not None and not _m.isfinite(args.mass_offset_ppm):
        sys.exit(f"--mass-offset-ppm must be a finite number, got {args.mass_offset_ppm}")
    from peaky.ms2 import replicates as RP
    if args.bootstrap < 0 or 0 < args.bootstrap < RP.BOOTSTRAP_MIN:
        sys.exit(f"--bootstrap must be 0 (none) or a number of resamples >= {RP.BOOTSTRAP_MIN}, "
                 f"got {args.bootstrap}")
    res = AN.analyze_run(tables, ions, k_max=args.k_max, ladder=not args.no_ladder_k4,
                         tol_ppm=args.tol_ppm, tol_mda=args.tol_mda, gas_mass=args.gas_mass,
                         iso_width=args.iso_width, mass_offset_ppm=args.mass_offset_ppm,
                         bootstrap=args.bootstrap, harmonics=not args.keep_harmonics,
                         adducts=adducts, adduct_notes=adduct_notes, rivals=groups,
                         rival_ppm=args.rival_ppm, pick_supported=args.pick_supported,
                         rival_notes=rival_notes)
    out = Path(os.path.expanduser(args.out_dir or args.run_dir))
    files = AN.write_outputs(res, tables, str(out), figures=not args.no_figures,
                             created_utc=datetime.now(timezone.utc).strftime(
                                 "%Y-%m-%dT%H:%M:%SZ"))
    p = res.params
    print(f"[ms2] {len(ions)} named ion(s); {p['gate_note']}; isolation width "
          + (f"{p['isolation_width_used']:g} Da ({p['isolation_width_source']})"
             if p["isolation_width_used"] else
             ("per parent (" + ", ".join(f"{k}: {w:g} Da" for k, w in p["isolation_widths"].items())
              + ")") if p.get("isolation_widths") else "unknown")
          + (f"; m/z axis offset {p['mass_offset_ppm']:+.1f} ppm ({p['mass_offset_source']})"
             if p.get("mass_offset_source") else ""))
    # an inclusion-list folder holds dozens to hundreds of parents and the
    # user names a few: the windows no named ion matches are summed up in one
    # line (each one's note stays in the manifest), not printed one by one --
    # apart from the windows whose named ion misses by an axis offset (within
    # the reach one is read over: `offset_hint_ppm`), summed up apart with the
    # offset they need. A rival group's window is never folded: its
    # arbitration line is printed, whatever the tables read there
    skipped = [w for w in res.windows
               if w.status == "skipped" and w.reason == AN.SKIP_NO_TARGET
               and w.arbitration is None]
    near = [w for w in skipped if _m.isfinite(w.offset_hint_ppm)]
    unnamed = [w for w in skipped if not _m.isfinite(w.offset_hint_ppm)]
    fold = len(unnamed) > MS2_ANALYZE_UNNAMED_SHOWN
    fold_near = len(near) > MS2_ANALYZE_UNNAMED_SHOWN
    folded = ({id(w) for w in unnamed} if fold else set()) | (
        {id(w) for w in near} if fold_near else set())
    for w in res.windows:
        if id(w) in folded:
            continue
        head = f"[ms2] parent {SRC.spectrum_key(w.parent_mz)}: {w.status}"
        if w.target:
            head += f"; target {w.target}"
            if w.co_isolates:
                head += " + " + ", ".join(w.co_isolates)
            head += f"; offset {w.offset_ppm:+.2f} ppm"
        if w.e50 is not None and len(w.e50):
            r = w.e50[(w.e50["ion"] == w.target) & (w.e50["curve"] == "F")].iloc[0]
            if r["flag"] == "interpolated":
                head += f"; E50 NCE {r['e50_nce']:.1f}"
                if _m.isfinite(r["e50_v"]):
                    head += f" ({r['e50_v']:.2f} V, E_cm {r['e50_ecm']:.3f} eV)"
                if r["boot_n"] > 0:
                    head += " " + _ms2_band(r)
            else:
                head += f"; E50 {r['flag'].replace('_', ' ')}"
        print(head)
        if w.classes is not None and len(w.classes):
            print("  class: " + "; ".join(f"{r['ion']} {r['adduct'] or '(no adduct)'} "
                                           f"{r['class']}" for _, r in w.classes.iterrows()))
        if w.arbitration is not None and len(w.arbitration):
            print("  " + _ms2_rival_line(w.rival_group, w.arbitration))
        for note in w.notes:
            print(f"  note: {note}")
    if fold_near:
        need = float(statistics.median([w.offset_hint_ppm for w in near]))
        print(f"[ms2] {len(near)} of {len(res.windows)} parents skipped: each named ion lies off "
              f"its located precursor by the folder's m/z axis offset (median {need:+.1f} ppm): "
              f"pass --mass-offset-ppm {need:+.1f} (each window's note is in "
              "ms2_analyze_manifest.json)")
    if fold:
        print(f"[ms2] {len(unnamed)} of {len(res.windows)} parents skipped: no named ion at "
              "their located precursor (name them with --ion / --ions; each window's note "
              "is in ms2_analyze_manifest.json)")
    for note in res.notes:
        print(f"  note: {note}")
    # what write_outputs wrote: the tables, every figure drawn, the manifest
    print(f"[ms2] wrote {', '.join([*files, 'ms2_analyze_manifest.json'])} -> {out}")
    _ms2_analyze_exit(res.windows)


def _ms2_analyze_exit(windows) -> None:
    """Exit 0 when a window was analysed, or read without an energy axis
    (energy-averaged spectra: the readings are written); exit 1 when nothing
    was read, with the cause the windows give -- the --ion hint for every
    window whose target was not named, also beside readings-only windows.
    The summary speaks for the windows it names: in a folder where some
    windows are readings-only and others skipped, it never says that no
    window has an energy axis (a skipped window was never looked at). A
    rival group's window the tables skip while another rival matches its
    precursor gives its own advice (`WindowResult.rival_hint`): never the
    --ion hint, and an axis offset only where the arbitration supports the
    rival the tables read (then it is summed up with the others)."""
    import math
    from statistics import median

    from peaky.ms2 import analyze as AN
    from peaky.ms2 import sources as SRC

    status = [w.status for w in windows]
    if "analysed" in status:
        return
    if not windows:
        sys.exit("[ms2] no MS2 parent in this folder (an MS1-only sample, or no MS2 spectrum "
                 "was extracted): nothing to analyse")
    # a rival group's window the tables skip while another rival matches its
    # precursor says what reads it (`analyze._rival_skip`): no --ion hint, and
    # an axis offset only where the arbitration supports the rival they read
    rival = list(dict.fromkeys(w.rival_hint for w in windows
                               if w.reason == AN.SKIP_NO_TARGET and getattr(w, "rival_hint", "")))
    plain = [w for w in windows
             if w.reason == AN.SKIP_NO_TARGET and not getattr(w, "rival_hint", "")]
    near = [w.offset_hint_ppm for w in plain if math.isfinite(w.offset_hint_ppm)]
    hint = ("name each window's target ion with --ion MZ=FORMULA (or --ions CSV)")
    if near:
        # the named ions miss by an axis offset: naming them again changes nothing
        need = float(median(near))
        hint = (f"{len(near)} window(s) miss their named ion by an m/z axis offset (median "
                f"{need:+.1f} ppm): pass --mass-offset-ppm {need:+.1f}"
                + ("; name the other windows' target ions with --ion MZ=FORMULA (or --ions CSV)"
                   if len(near) < len(plain) else ""))
    no_target = [SRC.spectrum_key(w.parent_mz) for w in plain]
    what = ("rival group window(s) skipped, the located precursor matching a rival other than "
            "the one the tables read: " + "; ".join(rival)) if rival else ""
    ro = [w for w in windows if w.status == "readings only"]
    if ro:
        if len(ro) == len(windows):
            print("[ms2] no window has energy-resolved spectra (energy-averaged only: a server "
                  "older than Mascope 1.8, or an averaged extract): the readings are written; "
                  "there is no energy axis for a breakdown")
            return
        print(f"[ms2] no window was analysed: {len(ro)} of {len(windows)} windows ("
              + ", ".join(SRC.spectrum_key(w.parent_mz) for w in ro)
              + ") hold energy-averaged spectra only (a server older than Mascope 1.8, or an "
              "averaged extract): their readings are written, with no energy axis for a "
              "breakdown")
        if no_target:
            print(f"[ms2] skipped with no named ion at the located precursor: "
                  f"{', '.join(no_target)} -- {hint}")
        if rival:
            print(f"[ms2] {what}")
        other = sorted({w.reason for w in windows
                        if w.status == "skipped" and w.reason != AN.SKIP_NO_TARGET})
        if other:
            print("[ms2] other windows skipped: " + "; ".join(other))
        return
    if no_target or rival:
        sys.exit("[ms2] no window was analysed: " + "; ".join(
            ([("" if near else "no named ion is at a located precursor; ") + hint]
             if no_target else []) + ([what] if rival else [])))
    sys.exit("[ms2] no window was analysed: "
             + "; ".join(sorted({w.reason for w in windows if w.reason})))


#: The per-scan tables an extraction writes beside the four (`--per-scan`,
#: `--file`); a re-run without them removes stale ones.
MS2_PER_SCAN_FILES = ("ms2_scans.csv", "ms2_scan_peaks.parquet")


def _write_ms2_outputs(res, out: Path, extra: dict | None = None) -> dict:
    """Write one extraction: ms2_spectra.parquet + .csv, ms2_parents.csv,
    ms2_window.csv, with the per-scan source ms2_scans.csv and
    ms2_scan_peaks.parquet, and ms2_manifest.json (sha1 of each file -- and of
    `extra`'s, already written: the kept /metadata payload -- the status, the
    server's refusal, the parameters, the per-scan report and the code
    identity; no credentials, no server URL). A re-run overwrites the folder
    and removes what it neither writes nor reads: per-scan tables, and a
    kept payload (`MS2_METADATA_FILE`) that is not in `extra`, so every file
    of the folder is in its manifest."""
    from peaky.ms2 import sources as SRC
    from peaky.reporting import provenance as PV

    out.mkdir(parents=True, exist_ok=True)
    written = {
        "ms2_spectra.parquet": lambda p: res.spectra.to_parquet(p, index=False),
        "ms2_spectra.csv": lambda p: res.spectra.to_csv(p, index=False),
        "ms2_parents.csv": lambda p: res.parents.to_csv(p, index=False),
        "ms2_window.csv": lambda p: res.window.to_csv(p, index=False),
    }
    if res.scans is not None:
        written["ms2_scans.csv"] = lambda p: res.scans.to_csv(p, index=False)
        written["ms2_scan_peaks.parquet"] = lambda p: res.scan_peaks.to_parquet(p, index=False)
    else:
        for name in MS2_PER_SCAN_FILES:
            (out / name).unlink(missing_ok=True)
    if MS2_METADATA_FILE not in (extra or {}):
        (out / MS2_METADATA_FILE).unlink(missing_ok=True)
    files = {}
    for name, write in written.items():
        write(out / name)
        files[name] = PV.sha1_file(str(out / name))
    files.update(extra or {})
    man = SRC.manifest(res, files=files,
                       created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    with open(out / "ms2_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=2, default=str)
    return files


def cmd_mcp(args) -> None:
    """Launch the peaky MCP server (drive the pipeline from an MCP client:
    ChatGPT Developer Mode, Claude Desktop, Cursor, ...). Credentials stay
    server-side; only small tool results cross the MCP boundary."""
    _require_creds()
    from peaky import mcp_server
    from peaky.assignment import reflists as RL
    # assign_sample / run_batch start NEW runs and take no --list-roles: names only, as `peaky assign | batch | pool`
    # without the flag; set for the server and its workers, recorded by every run
    os.environ[RL.LIST_ROLES_ENV] = RL.CLI_DEFAULT_LIST_ROLES
    # Banner on STDERR: on the stdio transport stdout carries JSON-RPC frames
    # only — a stray line there can corrupt the MCP protocol stream.
    where = "" if args.transport == "stdio" else f" at {args.host}:{args.port}"   # stdio binds no port
    print(f"[mcp] peaky MCP server on {args.transport}{where} (Ctrl-C to stop)", file=sys.stderr)
    print("[mcp] tools: health, list_workspaces/datasets/batches/samples, "
          "certify_neutrals, assign_sample, run_batch, job_status, list_jobs",
          file=sys.stderr)
    print(f"[mcp] list roles: {RL.CLI_DEFAULT_LIST_ROLES} (names only: the lists never steer assignment)",
          file=sys.stderr)
    mcp_server.serve(host=args.host, port=args.port, transport=args.transport)


def _add_selection_args(sp) -> None:
    """The presence-cover selection knobs shared by `batch` and `pool` (see
    docs/SAMPLING.md). The defaults ARE `sampling.K_MIN/K_MAX/MIN_GAIN` -- imported,
    not retyped, so the help text and the selector can never disagree."""
    from peaky.batch import sampling as SS

    sp.add_argument("--k-max", type=int, default=SS.K_MAX,
                    help="wall-clock budget: at most this many samples are assigned "
                         f"(default {SS.K_MAX}). A run that hits it while still gaining "
                         "is flagged in batch_summary.json['selection'].")
    sp.add_argument("--k-min", type=int, default=SS.K_MIN,
                    help="assign at least this many samples before the marginal-gain "
                         f"stop applies (default {SS.K_MIN})")
    sp.add_argument("--min-gain", type=float, default=SS.MIN_GAIN,
                    help="stop when the next sample would add fewer than this fraction "
                         f"of the batch's m/z bins (default {SS.MIN_GAIN:g} = "
                         # argparse %-expands help text, so a literal percent is %%
                         f"{SS.MIN_GAIN * 100:g}%%)")
    # the residual stage (sampling.py, THE RESIDUAL STAGE): a second, targeted
    # selection after the cover's merge, over the bins no assigned file holds
    sp.add_argument("--bright-sn", type=float, default=SS.BRIGHT_SN, metavar="SN",
                    help="THE COVERAGE RULE: every m/z unit that reaches this S/N (the line scorer's: "
                         "the server's S/N where the file's column passes the banded test, else the "
                         f"counting S/N) in any spectrum is held in an assigned spectrum where it is "
                         f"bright, or named with its reason in batch_summary.json['selection']['rule'] "
                         f"(default {SS.BRIGHT_SN:g})")
    sp.add_argument("--residual", action=argparse.BooleanOptionalAction,
                    default=SS.RESIDUAL_DEFAULT,
                    help="after the cover is assigned and merged, target the units that are bright "
                         "(--bright-sn) somewhere but bright in NO assigned file, unexplained by the "
                         "whole-batch stamp and not confirmed sidelobes: the fewest extra samples in "
                         "which each such unit is bright at >= "
                         # argparse %-expands help text, so a literal percent is %%
                         f"{SS.RESIDUAL_FRAC_OF_MAX * 100:g}%% of its maximum S/N are assigned too, "
                         "and the merge, the trace reconciliation and the time-series "
                         "stamp include them (merged rows carry `stage` = cover | "
                         f"residual). {'ON' if SS.RESIDUAL_DEFAULT else 'OFF'} by default; "
                         "--no-residual reproduces the cover-only run exactly.")
    sp.add_argument("--targeted", action=argparse.BooleanOptionalAction, default=SS.TARGETED_DEFAULT,
                    help="assign the extra picks (the episode stage's files, the residual stage's files, a "
                         "selected time slice) TARGETED: each searches formulas only around the units it was "
                         "picked for (their isotope envelope and channel partners), every peak of the file "
                         "still visible to the scoring; the cover's files stay full runs. "
                         f"{'ON' if SS.TARGETED_DEFAULT else 'OFF'} by default; --no-targeted assigns every "
                         "pick in full")
    sp.add_argument("--residual-min-x-edge", action=_Retired, help=argparse.SUPPRESS,
                    replacement="--bright-sn (the residual stage's floor is the coverage rule's S/N, not an "
                                "edge multiple)")
    sp.add_argument("--residual-min-cps", type=float, default=None,
                    help="an ABSOLUTE floor for the residual stage in cps: a target's maximum must "
                         "also reach it (default: none)")
    sp.add_argument("--residual-k-max", type=int, default=SS.RESIDUAL_K_MAX,
                    help="optional safety cap on the residual stage's extra samples (default: none). "
                         "A cap that leaves a bright target out breaks the coverage rule and is flagged "
                         "in batch_summary.json['selection']['residual'] and ['rule']")


class _Retired(argparse.Action):
    """A flag that no longer exists: using it stops with what replaced it (`replacement=`)."""

    def __init__(self, option_strings, dest, replacement: str = "", **kw):
        kw.setdefault("nargs", "?")
        super().__init__(option_strings, dest, **kw)
        self.replacement = replacement

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} was retired with the coverage rule: use {self.replacement}")


def _add_slice_args(sp) -> None:
    """The long-file time-slice knobs (batch/slices.py, docs/SAMPLING.md §3f): `batch` only. A file longer than
    --slice-above joins the coverage rule as --slice-min slices beside its average (assign_batch.run)."""
    from peaky.batch import slices as _SL

    sp.add_argument("--slice-above", type=float, default=_SL.SLICE_ABOVE_MIN, metavar="MIN",
                    help="a file (sample item) longer than MIN minutes is cut into time slices of --slice-min "
                         f"minutes, each a virtual sample read from the server's per-peak time series "
                         f"(default {_SL.SLICE_ABOVE_MIN:g}; 0 = off). The slices join the coverage rule "
                         "beside the file average: a unit bright only in a slice is assigned from that slice")
    sp.add_argument("--slice-min", type=float, default=_SL.SLICE_MIN, metavar="MIN",
                    help=f"length of a time slice in minutes (default {_SL.SLICE_MIN:g}; 0 = off); a tail "
                         f"under {_SL.SLICE_TAIL_MIN_FRAC:g} of a slice joins the last slice")
    sp.add_argument("--refresh-slice-cache", action="store_true",
                    help="discard the cached slice reads and the time-series ledger's refusals of every sliced "
                         "sample and read them again (the cache is otherwise kept while the server's peak list "
                         "of the sample is unchanged)")


def _add_episode_args(sp, *, default: bool) -> None:
    """The episode stage's switch, coverage threshold and optional cap (sampling.py, THE EPISODE STAGE): `batch`
    (on by default, sampling.EPISODE_DEFAULT) and `pool` (off, sampling.EPISODE_POOL_DEFAULT;
    `_add_pool_episode_args` adds the pool's per-group cap and scope)."""
    from peaky.batch import sampling as SS

    sp.add_argument("--episodes", action=argparse.BooleanOptionalAction,
                    default=default,
                    help="right after the cover, give every short bright EPISODE of the batch "
                         "(units present in 3 to max(19, 1%% of the samples) samples, "
                         f"lift >= {SS.EPISODE_MIN_LIFT:g}, detected at S/N >= {SS.EPISODE_BRIGHT_SN:g} at their "
                         "peak, grouped by time overlap) that holds a unit peaking at S/N >= "
                         "--bright-sn its peak sample, that unit's own peak sample and up to "
                         f"{SS.EPISODE_NEIGHBOURS} neighbours, assigned with the cover's files "
                         "(tables/episodes.csv; per-file rows flagged `episode`). "
                         + ("ON by default here; --no-episodes reproduces the run without the stage exactly."
                            if default else
                            "OFF by default here (--episodes opts in); --no-episodes is the default run."))
    sp.add_argument("--episode-min-x-edge", action=_Retired, help=argparse.SUPPRESS,
                    replacement="--bright-sn (an episodic unit qualifies at the coverage rule's S/N)")
    sp.add_argument("--k-episode-max", type=int, default=SS.K_EPISODE_MAX, metavar="N",
                    help="optional safety cap on the files the episode stage adds (default: none). "
                         "A cap that leaves a wanted file out breaks the coverage rule and is flagged "
                         "in batch_summary.json['selection']['episodes']")
    from peaky.batch import episode_evidence as _EE
    sp.add_argument("--episode-evidence", choices=_EE.MODES, default=_EE.MODE,
                    help="what an episodic reading in <= 3 files the files' vote made Assigned becomes when its "
                         "episode's own evidence fails (docs/MERGE.md step 6g): 'promote-only' (default) -- kept "
                         "Assigned with the note; 'measured' -- Candidate only when a measurement contradicts it "
                         "(an isotope line read against it, a rival an isotope fact favours, a hold; never the "
                         "mass window); 'strict' -- Candidate on any failed clause. A Candidate that passes is "
                         "promoted in every mode")


def _add_topup_args(sp, *, default: bool) -> None:
    """The evidence top-up stage's switches (batch/topup.py): `pool` (on by default) and `batch` (off)."""
    sp.add_argument("--evidence-topup", action=argparse.BooleanOptionalAction, default=default,
                    help="after the residual stage, give every merged line the files its evidence-level isotope "
                         "test needs: a line testable in fewer than the levels' file minimum is searched "
                         "(targeted) in the files where THAT line is brightest, in descending order of its own "
                         "S/N, until the test has its files or no further file holds it; no file budget "
                         "(tables/evidence_topup.csv, selected_samples role 'topup', batch_summary.json "
                         "['selection']['evidence_topup']). A memory guard stops it only as a crash guard, with "
                         f"a WARNING. {'ON' if default else 'OFF'} by default here; --no-evidence-topup "
                         "reproduces the run without the stage exactly.")
    sp.add_argument("--evidence-topup-tof", action="store_true", default=False,
                    help="also run the evidence top-up on a TOF-class batch with a fitted mass axis (off by "
                         "default: a targeted TOF read is not evidence at the decoy level measured)")


def _add_pool_episode_args(sp) -> None:
    """The POOLED episode stage's extra knobs (sampling.py, THE POOLED EPISODE STAGE), beside
    `_add_episode_args` (whose --k-episode-max is then the pool's total cap)."""
    from peaky.batch import sampling as SS

    sp.add_argument("--k-episode-group-max", type=int, default=SS.K_EPISODE_GROUP_MAX, metavar="N",
                    help="optional cap on the files the episode stage adds PER GROUP (default: none; "
                         "--k-episode-max is the pool's total). Uncapped, a pool of many groups can add "
                         "many files (each one more file assigned and held in memory). A cap that leaves a wanted file out is "
                         "flagged in batch_summary.json['selection']['episodes'] (by_group)")
    sp.add_argument("--episode-scope", choices=SS.POOL_EPISODE_SCOPES, default=SS.POOL_EPISODE_SCOPE,
                    help="where the pool's episodes are found: 'group' (each group's own spectra, as its "
                         "batch; the default), 'pool' (the whole pool in one time order: a line in a few spectra of "
                         "several groups counts as episodic there) or 'both' (the groups, then the pool over "
                         "the units no group holds). 'pool' and 'both' run one episode universe over EVERY "
                         "pool row: about 5x the memory of 'group' at that step (several GB on a pool of "
                         "~10 M rows; the run log warns above 2 M rows)")
    sp.add_argument("--episode-full-search", action="store_true", default=False,
                    help="assign the episode picks in full (every peak searched, as a cover file) instead of "
                         "targeted on the units each newly holds plus its episodes' units (the batch's way, "
                         "the default). A line the cover already holds is then read in the episode files too")


def _auto_or_float(v: str):
    """argparse type for --occurrence-min: 'auto' or a number."""
    if str(v).strip().lower() == "auto":
        return "auto"
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a number, got {v!r}")


def _add_rolling_flag(p) -> None:
    p.add_argument("--rolling-centre", action="store_true", default=False,
                   help="trace-level reconciliation with the ADAPTIVE centre: every merged "
                        "ion's trace is measured for per-spectrum noise and random-walk drift "
                        "(batch.centre), its centre rolls along the batch where the drift is "
                        "resolvable, its stamping window is sized from its own scatter, and the "
                        "stamp follows the moving centre. Off = one batch centre and one window "
                        "per ion, as before")


def _add_cross_set_strict_flag(p) -> None:
    p.add_argument("--cross-set-strict", dest="cross_set_strict", action="store_true",
                   help="only NARROWS the default cross set: a TOF-class --corroborate run dir counts a "
                        "neutral for the merge vote only when the default rule holds it AND it has a "
                        "fact of its own on a merged row it holds Assigned (never one at the merged level 5b): "
                        "an in-band 37Cl / 81Br line of an element E the NEUTRAL carries that is the neutral's "
                        "-- the neutral holds more than half of the ion's atoms of E, or the line substitutes "
                        "more atoms of E than the reagent adduct supplies (a 2x81Br line of a mono-bromo "
                        "neutral's [M+Br]- ion counts, its single 81Br line does not: the reagent could have "
                        "made it) -- or a curated-list identity of the merged row (a NAMED 'reflist:' or "
                        "'registry:' entry ('<id> = <name>') of the merged ledger's context column that the "
                        "levels' listed-token rule counts: an active lift-role source (the roles the partner "
                        "run recorded), not a generic registry label; a class entry, a generic label and an "
                        "entry of a count-role or unmapped list never count; the row needs a level of its own, not "
                        "'reagent' or 'NA', on a pair with no Assigned "
                        "5b row; a per-file level never counts; it never adds a neutral the default rule "
                        "lacks). The run's own vote is unchanged. Recorded, with its scope, the members it "
                        "kept, the neutrals it dropped from the final set (with each source's reason), the "
                        "sources it could not class or read in full, each with the rule it was read by "
                        "(read_by): 'default rule' (no width model, an Orbitrap class), 'stored levels' (no "
                        "per-file ledger with a role column), 'strict rule, lines "
                        "only' (no evidence_level column, or one blank on every Assigned row) or "
                        "'strict rule, no curated lists' "
                        "(no context column), the neutrals of the sources it did not judge by name, and the "
                        "list roles each judged source was read with, in "
                        "batch_summary and the run manifest only when on. A TOF-class partner whose "
                        "merged_ledger.csv is missing, empty or lacks the tier / neutral_formula / adduct column, "
                        "or whose recorded list roles are damaged, is refused before any work. Needs "
                        "--corroborate; refused on "
                        "`peaky pool`. Off (default) = as before")
    p.add_argument("--cross-set-strict-scope", dest="cross_set_strict_scope", choices=("row", "neutral"),
                   default=None,
                   help="with --cross-set-strict only: 'row' (default) -- the merged row that carries the "
                        "neutral's own line must itself be Assigned; 'neutral' -- the line may sit on any "
                        "adduct of a neutral the partner holds Assigned on some adduct")


def _add_trace_label_order_flag(p) -> None:
    p.add_argument("--trace-label-order", choices=("files", "vote"), default="files",
                   help="which label keeps a trace where several merged rows land on one: 'files' "
                        "(default) ranks the merged row's file count first; 'vote' ranks as the merge's "
                        "vote ranks ions (regular reading, evidence class, files carrying the ion, ...); "
                        "under 'vote' batch_summary.json traces records where the two orders keep "
                        "different labels (n_label_differs, label_differs, label_differs_truncated)")


def _add_corroborate_flag(p) -> None:
    p.add_argument("--corroborate", action="append", default=[], metavar="SOURCE",
                   help="a run dir, an out-dir holding one run, or a ledger CSV of the "
                        "other reagent channel or the other instrument on the same air; "
                        "repeatable. It feeds the merge vote's evidence class and (Orbitrap "
                        "run dirs) the other-source partner tag, which never unlocks an "
                        "evidence level but can anchor the series exclusion that lifts a "
                        "pair out of 5a (docs/EVIDENCE_LEVELS.md). On a TOF batch the first "
                        "TOF-class run dir is the same instrument's other reagent channel on "
                        "the same air: it registers the TOF axis and gives the cross fact "
                        "(docs/EVIDENCE_LEVELS.md section 1.3). A single sample has neither: "
                        "`peaky assign` records it and ignores it")


def _add_side_channels_flag(p) -> None:
    """`--side-channels`, shared by assign / batch / pool."""
    p.add_argument("--side-channels", nargs="+", default=None, metavar="ADDUCT",
                   help="side channels: extra adducts scored beside the reagent's analyte "
                        "channels when the server has their mechanism. Default: the ones the "
                        "reagent profile declares -- [M+NH4]+ on Ur (kept or re-read as the "
                        "protonated amine by the batch's amine gate), none on every other "
                        "built-in profile. Give a list to open exactly those instead (e.g. "
                        "--side-channels '[M+CO3]-' on a source with real CO3- chemistry, "
                        "'[M+Br2]-' for di-bromide clusters) or 'none' to close them all "
                        "(Ur included). [M+CO3]-, [M+Br2]- and [M+Na]+ are off by default: on "
                        "the batches measured they mostly re-read ions the run already held "
                        "or had no support of their own. The opened channels are recorded per "
                        "file and in batch_summary.json (side_channels)")


def _side_channels_arg(values):
    """The `--side-channels` values as the cfg stores them: None (flag not given:
    the profile decides), () for `none`, else the tuple of adducts -- each one a
    channel the server can score (`io_mascope.ADDUCT_TO_MECH`) or an acid-cluster
    decomposition channel (`chemistry.ACID_CLUSTER_CHANNELS`, opened per file on
    evidence), or the command stops naming the ones it can take."""
    if values is None:
        return None
    from peaky.chem import chemistry as C
    from peaky.chem import profiles
    from peaky.io import io_mascope as IO

    words = [str(v).strip() for v in values if str(v).strip()]
    if any(w.lower() == profiles.SIDE_CHANNELS_NONE for w in words):
        if len(words) > 1:
            sys.exit("--side-channels: 'none' closes every side channel; give it alone")
        return ()
    side_ok = [a for a in IO.ADDUCT_TO_MECH if a not in IO.PROFILE_ONLY_ADDUCTS]
    only = [w for w in words if w in IO.PROFILE_ONLY_ADDUCTS]
    if only:
        sys.exit(f"--side-channels: {', '.join(only)} opens only as a reagent profile's analyte "
                 "channel (--reagent LUMO_neg), never as a side channel")
    bad = [w for w in words if w not in side_ok and w not in C.ACID_CLUSTER_CHANNELS]
    if bad:
        sys.exit(f"--side-channels: no server mechanism for {', '.join(bad)}; a side channel is "
                 f"one of {', '.join(side_ok + list(C.ACID_CLUSTER_CHANNELS))} (or 'none')")
    return profiles._side_tuple(words)


def _tof_flag_mz(v: str) -> float:
    """argparse type for --tof-flag-mz: an m/z above 0."""
    from peaky.assignment import mass_only as MO
    try:
        return MO.check_threshold(v)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _add_tof_flag_arg(p) -> None:
    p.add_argument("--tof-flag-mz", type=_tof_flag_mz, default=None, metavar="MZ",
                   help="TOF mass-only flag: on a TOF-class run every Assigned reading that no "
                        "attached isotope line in any Assigned file speaks for is "
                        "flagged (column mass_only + mass_only_reason), never demoted. At or "
                        "above this m/z the reason says the formula space is saturated (a "
                        "shifted-mass decoy is Assigned as often as the real spectrum, measured "
                        "on two TOFs), below it that the reading rests on mass alone. Default "
                        "350; recorded in batch_summary['tof_flag'] and the run manifest. "
                        "No effect off a TOF")


def _add_sidelobe_flag(p) -> None:
    p.add_argument("--no-sidelobe-guard", action="store_true", default=False,
                   help="turn off the Orbitrap same-spectrum side-lobe guard. By default, on an "
                        "Orbitrap-class run, a weak peak 1-5 line widths beside a >= 50x brighter "
                        "line of the same file that is narrower than a line, sits at the lobe's "
                        "offset or has a mirror lobe is marked 'artifact' before pass 0 and never "
                        "given a formula (PassConfig.sidelobe_guard; the per-file stats record "
                        "'sidelobe_guard'). No effect off an Orbitrap")


def _add_iso_child_owner_flag(p) -> None:
    p.add_argument("--iso-child-owner", action="store_true", default=False,
                   help="attach an arbitration winner's isotope lines only to a peak that holds that winner's "
                        "ion formula; a line attached in one commit_winners call keeps its first parent, and "
                        "lines are taken best parent eff_score first (PassConfig.iso_child_owner; the run "
                        "manifest records it; a single-file run's stats add iso_child_owner_counts: the "
                        "lines not attached, by reason). Covers commit_winners' children only, one call at a time: a "
                        "line can still move between pass-3 families or halogen sets and between passes, the "
                        "other attaching routes are not covered, and a parent's isotopologues list still names "
                        "every scored line. Default off: any M0 on the parent peak takes them")


def _add_stable_ties_flag(p) -> None:
    p.add_argument("--stable-ties", action="store_true", default=False,
                   help="sort exactly equal eff_scores stably, so the input order decides a tie "
                        "(PassConfig.stable_ties; the run manifest records it; a single-file run's stats add "
                        "stable_ties_counts: the rows in an exact eff_score tie, per sort). "
                        "Covers the eff_score sorts of "
                        "arbitration and commit_winners only, not the ion_score sorts of the isotope-gated "
                        "recovery and the reference-list rescue. Default off: the order among exact ties is "
                        "the installed pandas / numpy quicksort's")


def _add_iso_response_flag(p) -> None:
    p.add_argument("--iso-response", dest="iso_response", choices=("auto", "area", "off"), default=None,
                   help="how an Orbitrap-class run reads its isotope lines (PassConfig.iso_response): 'auto' "
                        "(default) by peak area, against the file's own minor-line response fitted on its "
                        "committed CHO/CHON rows after calibration (a 13C line near the scans' detection floor "
                        "reads low in the summed peak list); 'area' by area against the natural abundance; "
                        "'off' by height against the natural abundance (as 0.10.0b1 reads them). The per-file stats "
                        "record 'iso_response'. No effect off an Orbitrap")


def _level_options_arg(args) -> dict:
    """--level-options parsed ('k=v,...' -> {k: v}) and checked before any run starts (levels.universe.text_problems):
    an item that is not k=v, an option given twice with different values, an unknown key, a retired option
    (levels.naming.RETIRED_OPTIONS: cluster_split) and a value outside levels.naming.LEVEL_OPTION_VALUES exit with
    ONE message naming every problem."""
    from peaky.assignment.levels import universe as UV
    opts, probs = UV.text_problems(getattr(args, "level_options", None))
    if probs:
        sys.exit("[level-options] " + "; ".join(probs))
    return opts


def _add_iso_merge_flag(p) -> None:
    p.add_argument("--iso-merge", dest="iso_merge", action="store_true", default=False,
                   help="score the predicted isotope lines one picked peak holds as one line (PassConfig.iso_merge): "
                        "sub-lines of one nominal mass that the run's width model cannot separate (81Br / 37Cl, "
                        "13C2 / 18O, 13C / 15N ...) are merged into one line at the apex of the members' summed "
                        "profile (apex m/z, apex height as the share; in every read mode, for an area read the "
                        "stated approximation) before matching, instead of each being matched alone to the one merged peak and "
                        "charged as absent. Without a width model the merge reads an Orbitrap at R 240 000 at "
                        "m/z 200. Default off (every predicted line matched alone); the per-file stats record "
                        "'iso_merge'")


def _add_iso_absence_flags(p) -> None:
    p.add_argument("--iso-absence-pdet", dest="iso_absence_pdet", choices=("off", "on"), default=None,
                   help="on an Orbitrap-class run, weight a predicted isotope line the fit charges as absent by its "
                        "detection probability at its predicted S/N (natural share x the M0's S/N; an Orbitrap "
                        "detection curve, half detected at S/N ~5.9) instead of its full share "
                        "(PassConfig.iso_absence_pdet): a charge can only fall, and only where the S/N-3 gate "
                        "charges today. Default off; other classes: not applied. The per-file stats record "
                        "'iso_absence_pdet' when on")
    p.add_argument("--iso-absence-reagent-line", dest="iso_absence_reagent_line", choices=("off", "on"),
                   default=None,
                   help="on a TOF-class run, leave the reagent's own heavy-halogen line (81Br of [M+Br]- for a "
                        "Br-free neutral; 37Cl of [M+Cl]- likewise) out of the score when it has no matched peak, "
                        "the fit charges it, and a picked peak no line of the envelope matched (one in the line's "
                        "own window included), at least as tall as the line's predicted height, lies within 1 FWHM "
                        "of the run's width model; under --iso-merge only a merged line whose heavy-halogen member "
                        "carries >= 0.90 of its share "
                        "(PassConfig.iso_absence_reagent_line). A neutral's own halogen line is never left out. "
                        "Default off; other classes: not applied. The per-file stats record "
                        "'iso_absence_reagent_line' when on")


def _add_universe_flags(p, *, assign: bool) -> None:
    """--universe / --universe-roles / --level-options (and on an assignment --list-roles / --reproduce)."""
    p.add_argument("--universe", default=None, metavar="V|PATH|none",
                   help="the name universe the levels read (an installed version, a bundle dir, or 'none'); "
                        "default: the newest installed build (a relevel: the run's recorded version)")
    p.add_argument("--universe-roles", dest="universe_roles", default=None, metavar="TOML",
                   help="a roles override merged over data/universe/sources.toml (recorded in the run)")
    p.add_argument("--level-options", dest="level_options", default=None, metavar="k=v,...",
                   help="level options (tof_3c_base=4a|4b, inpass_listed=active|all, row_open=on|off, "
                        "hc0_g6=require|ignore, rule=universe|legacy, hc0_routes=on|off, "
                        "hc0_vk=on|off, hc0_step1=on|off, hc0_rownull=a_class|r_class|r_tw, "
                        "own_line_open=on|off (on a urea or EasyIC run a zero-budget Cl opens per row on its own "
                        "37Cl line where the HC0 table is absent or refused as a whole; row_open=off turns it off too), "
                        "series_name_hold=on|off (a CH2 series member, >= 4 members, takes no 3c from one named "
                        "compound), br_own_line_open=on|off (inside own_line_open, on the same runs: a zero-budget Br "
                        "opens per row on its own merged 81Br / 37Cl lines), label_alone_4b=on|off (on: a pinned reading "
                        "whose only 4a fact is the 15N label reads 4b), cluster_partner=on|off (off by default: on the "
                        "plain urea profile of an Orbitrap run a urea cluster open only against its covalent X+urea "
                        "[M+H]+ reading, and held by nothing else, is settled by its [M+H]+ partner at 4b or better "
                        "whose time series correlates, after the internal pass so no other row moves), "
                        "cluster_partner_min_r=<a number in (0, 1]> (default 0.9), cluster_partner_min_points=<an integer "
                        "from 3 to 1000000> (default 30), cluster_partner_r=cm|raw (default cm: the r with the common "
                        "trend removed; raw: the r of log heights, kept for comparison); not changed by relevel "
                        "--names-only; "
                        "cluster_split is retired and refused)")
    if assign:
        p.add_argument("--list-roles", dest="list_roles", default=None, metavar="on|off|none|PARTS",
                       help="the lists' assignment-time roles: off (default: names only -- the lists name a pinned "
                            "formula and never steer assignment; the pass-0 registry keeps its roles), on (lists act "
                            "as prior, exemption, rescue and re-arbitration), none (no pass 0, no list), or parts "
                            "prior=0,rescue=1,... over on; 'legacy' only with --reproduce RUN")
        p.add_argument("--reproduce", default=None, metavar="RUN",
                       help="the old run (pre-switch, no list_roles in its batch_summary) that --list-roles legacy "
                            "reproduces (refused without --list-roles legacy)")


def _apply_universe_flags(args) -> None:
    """Validate the universe / list-roles flags and hand them to this process and its workers (environment)."""
    import json
    import os
    from peaky.assignment import reflists as RL
    from peaky.assignment.levels import universe as UV
    from peaky.lists.universe import schema as SCH
    spec = getattr(args, "list_roles", None)
    rep = getattr(args, "reproduce", None)
    if rep and spec != "legacy":
        # --reproduce names a pre-switch run, which only 'legacy' reproduces: never a names-only (or other) run
        # recorded as its reproduction
        raise SystemExit("--reproduce RUN reproduces a pre-switch run with --list-roles legacy only: give "
                         f"--list-roles legacy (got {spec or 'no --list-roles'})")
    from peaky.io import replay as RP
    if hasattr(args, "list_roles") and not spec and RP.replaying():
        # a replay record is in force ($PEAKY_REPLAY_DIR, the env route): the record's own --list-roles applies, and
        # a record made before the names-only default holds none -- the default would be an environment miss
        rec = (RP.recorded_steering(os.environ[RP.ENV_REPLAY]) or {}).get(RL.LIST_ROLES_ENV)
        if rec and rec != RP.PRESENT:
            os.environ[RL.LIST_ROLES_ENV] = rec
        else:
            os.environ.pop(RL.LIST_ROLES_ENV, None)
    elif hasattr(args, "list_roles") and not spec:
        # a new assignment run without --list-roles: names only; recorded in the run
        spec = RL.CLI_DEFAULT_LIST_ROLES
    if spec or rep:
        rep_key = None
        if rep:
            sp = os.path.join(rep, "batch_summary.json")
            summ = json.load(open(sp)) if os.path.isfile(sp) else {}
            if summ.get("list_roles"):
                raise SystemExit("--reproduce: that run already records its list roles; reproduce it with its own "
                                 f"preset ({summ['list_roles'].get('preset')})")
            from peaky.reporting import run_identity as RID
            try:
                rep_key = RID.run_key(rep)
            except RID.NoIdentity as e:
                raise SystemExit(f"--reproduce: {e}")
        try:
            RL.parse_list_roles(spec, reproduce=rep_key, new_run=True)
        except RL.ListRolesError as e:
            raise SystemExit(f"[list-roles] {e}")
        os.environ[RL.LIST_ROLES_ENV] = (spec or "on") + (f"|{rep_key}" if rep_key else "")
    # one source of truth for this process and the batch workers it spawns (they re-read the environment at
    # import): a flag sets its variable, an absent flag clears it -- an inherited or stale variable never reaches
    # the workers while this process runs on the defaults (-j1 and -jN agree)
    for flag, env, val in (("universe", UV.ENV_SPEC, lambda v: v),
                           ("universe_roles", UV.ENV_ROLES, os.path.abspath),
                           ("level_options", UV.ENV_OPTIONS, lambda v: v)):
        if getattr(args, flag, None):
            os.environ[env] = val(getattr(args, flag))
        else:
            os.environ.pop(env, None)
    try:
        UV.configure(spec=getattr(args, "universe", None),
                     roles=SCH.load(args.universe_roles) if getattr(args, "universe_roles", None) else None,
                     options=_level_options_arg(args) or None)
    except SCH.RolesError as e:         # e.g. roles that break the licence rule (schema.check_redistribution)
        raise SystemExit(f"[universe] {e}")


def _add_tier_calibration_flags(p) -> None:
    p.add_argument("--tier-calibration", dest="tier_calibration", default=None, metavar="CAL.JSON",
                   help="a calibration json (`peaky calibration pool`): lent ONLY to a file whose own core "
                        "and the batch's pooled core both fall short of a tier calibration, as 'campaign' "
                        "(the json's reagent, polarity and scan range match the batch) or 'lent' (another "
                        "scan range, when the batch's own core scatter is at most 1.5x the lender's). A file "
                        "that calibrates either way is unchanged. batch_summary 'levels_calibration' says how "
                        "it was read; the json's sha256 goes into run_manifest.json")
    p.add_argument("--tier-calibration-lent", dest="tier_calibration_lent", action="store_true", default=False,
                   help="allow the --tier-calibration json of ANOTHER reagent of the same polarity and "
                        "instrument class over the same days to be lent ('lent'); never implicit")
    p.add_argument("--tier-calibration-force", dest="tier_calibration_force", action="store_true", default=False,
                   help="lend the --tier-calibration json's window to the files whose own core and the batch's "
                        "pooled core both fall short even when the transfer check refuses it; same reagent, "
                        "polarity and instrument class only (never across reagents, never with a json whose own "
                        "core contradicts its stated reagent or polarity: charge signs, adducts, ion = neutral + "
                        "adduct, and a labelled reagent's label). The refusal is recorded as "
                        "overridden in batch_summary 'levels_calibration' (read_as 'lent', forced true) and the "
                        "manifest, with per-m/z-bin flatness and scatter warnings that move no level. Needs "
                        "--tier-calibration")


def _add_isotope_guard_flag(p) -> None:
    p.add_argument("--isotope-guard", dest="isotope_guard", choices=("note", "demote"), default=None,
                   help="the isotope-contradiction guard's mode (PassConfig.isotope_guard): 'note' (default) "
                        "records the Assigned readings whose own 13C / 34S / 37Cl lines contradict them -- the "
                        "per-file and merged 'isotope_guard' records and the tier_reason note -- and moves no "
                        "tier; 'demote' also makes them Candidate. Both modes skip a file whose own 13C counts "
                        "fail its reference rows and a 13C line that is a blend or too faint to test")


def _add_isotopologue_flag(p) -> None:
    p.add_argument("--no-isotopologue-gate", dest="no_isotopologue_gate", action="store_true", default=False,
                   help="keep merged rows that sit on another merged ion's isotope line (13C, 18O, 15N, "
                        "34S, 37Cl, 81Br, Si) at its expected area ratio across the batch. By default, on "
                        "an Orbitrap-class batch with a width model whose time series carries peak areas, "
                        "such a row (unless a curated list stands behind it) leaves "
                        "the merged ledger and its line is stamped as the parent's isotopologue "
                        "(tables/isotopologue_rows.csv). For A/B runs")


def _add_mass_axis_flag(p) -> None:
    p.add_argument("--mass-axis", choices=("auto", "locks", "reference", "off"), default="auto",
                   help="before the run picks its cover or assigns anything, model the batch's m/z "
                        "axis and correct the time series and every file's peak table with it. "
                        "auto (default): on an Orbitrap, from the batch's own peaks -- "
                        "calibration-free locks (peaks whose formula is unique within +-5 ppm once "
                        "their own isotope lines strike the rivals, and peaks one exact unit step "
                        "from two locks), a spline through them and the steps the axis takes, "
                        "applied when it predicts held-out locks -- falling back to the reagent's "
                        "reference ions when the locks cannot build a model. locks / reference: "
                        "force one. A TOF, a pool of several batches and server-side scoring are "
                        "measured, not corrected. Recorded in batch_summary['mass_axis'], "
                        "tables/mass_axis_locks.csv and tables/mass_axis.csv. off = skip it")
    p.add_argument("--axis-fingerprints", choices=("auto", "refresh", "off"), default="auto",
                   help="whether to read each sample's Orbitrap axis fingerprint from the server. The "
                        "fingerprint is Mascope's measurement, made when the raw file was converted, of the "
                        "m/z steps the mass calibration left between the instrument's frequency bands "
                        "(0.3 ppm to tens of ppm at the band edges; a lock mass cannot remove them and the "
                        "lock model above stops at them). auto (default): on an Orbitrap batch in the "
                        "lock-model path, when every sample has a usable fingerprint of one calibration, "
                        "the band steps are taken out first and the lock model is fitted on the step-free "
                        "axis; the result is applied only when it passes a gate (no step left at a band "
                        "edge, a predictive fit, no shorter reach and no worse held-out error than the "
                        "plain lock model, which is kept as the fallback). With no fingerprint served (an "
                        "older server, a file that is not an Orbitrap's, a TOF) the run is unchanged; a "
                        "document served but unusable (e.g. status missing: not fingerprinted yet) changes "
                        "no correction and is recorded in batch_summary['mass_axis']['frame']; an applied "
                        "frame there and in tables/mass_axis_frame.csv. refresh = read "
                        "them from the server again, past the cached copies (a file fingerprinted anew by a "
                        "newer reader or a backfill), and cache the final, readable ones. off = never ask "
                        "for them: reproduces the previous behaviour exactly")
    p.add_argument("--axis-fingerprint-dir", metavar="DIR", default=None,
                   help="read the fingerprints as DIR/<sample item id>.json instead of asking the server "
                        "(documents computed locally, offline runs, tests)")


def _add_trace_first_flags(p) -> None:
    p.add_argument("--trace-first", action="store_true", default=False,
                   help="assign the batch's persistent ions ONCE from their centred traces "
                        "(batch.tracefirst) instead of a cover of files: traces are built, "
                        "centred, gated, corrected by the mass-qc wave and handed to the engine "
                        "as one synthetic sample, which then goes through the same merge / "
                        "stamp / residual stages. EXPERIMENTAL: on the one batch it has been "
                        "A/B'd against (a 4-day mixed-reagent TOF) it recovered 48%% of the "
                        "ions a file cover found in >=2 files and assigned 258 against 618, "
                        "because the isotope evidence that earns Assigned lives inside a "
                        "spectrum and a trace sample averages it away. Use it for batch-level "
                        "centred masses, not to replace the cover")
    p.add_argument("--trace-episodes", action="store_true", default=False,
                   help="with --trace-first, also seed traces BELOW the occurrence floor when "
                        "a candidate's detections are packed into one stretch of the campaign "
                        "and it clears the noise edge -- a short plume never recurs across a "
                        "batch, so the persistence floor cannot see one. Off by default: it is "
                        "not yet validated end to end")
    p.add_argument("--resolving-power", default=None, metavar="R|auto",
                   help="peak width: sizes --trace-first's dedup cell (0.4 HWHM) and stamps the "
                        "resolvability flag on every per-file ledger (a blended peak with no "
                        "isotope / second-channel / series corroboration is capped at "
                        "Candidate; 'none' skips the stamp). Default 'auto': MEASURE it from the raw "
                        "profile of isolated peaks across the batch's mass range, which also "
                        "reports how it scales (constant on a TOF, as m^-1/2 on an Orbitrap). "
                        "Give a number to declare it instead (e.g. 6500), which assumes it is "
                        "the same at every mass")


def _add_admission_args(sp) -> None:
    """The admission gate (assignment/admission.py): brightness OR persistence.
    Defined ONCE here for `assign`, `batch` and `pool` -- the three flags are one
    gate and must read the same on every subcommand."""
    sp.add_argument("--height-cutoff-x-edge", type=_auto_or_float, default=None,
                    help="brightness path of the admission gate as a multiple of each "
                         "sample's noise edge (the 1st percentile of its picked peak "
                         "heights). Instrument-independent: the edge is ~0.8 cps on a "
                         "TOF and ~800 cps on a reagent-in-range Orbitrap mode. "
                         "'auto' derives the multiple from the batch's own peaks: the "
                         "smallest of 1/1.5/2/3/5/8/12/20 at which the peaks it admits "
                         "are at most 20%% transient (a picker that stops at the noise "
                         "edge keeps 1.0; one that picks into the noise is raised, and "
                         "the persistence path keeps the recurring weak ions). "
                         "Default: the reagent profile's own multiple when it carries "
                         "one, else 'auto' (1.0 for a single sample with no batch); "
                         "ignored when --height-cutoff is given")
    sp.add_argument("--height-cutoff", type=float, default=None,
                    help="ABSOLUTE brightness gate in cps for the height-gated passes "
                         "(overrides --height-cutoff-x-edge; default: none, edge-relative)")
    sp.add_argument("--occurrence-min", type=_auto_or_float, default="auto",
                    help="persistence path: a peak whose m/z bin holds a peak in at least "
                         "this fraction of the batch's spectra is eligible for formula "
                         "search even below the height gate. 'auto' (default) derives the "
                         "split from the batch's own bimodal occurrence distribution "
                         "(Otsu; typically 0.4-0.55); a number fixes it; 0 = brightness "
                         "only. Needs the batch time series (batch/pool, or assign --ts-batch).")


def build_parser() -> argparse.ArgumentParser:
    import peaky                                # local: no package-cycle at import
    ap = argparse.ArgumentParser(
        prog="peaky",
        description="Peaky — reproducible multi-pass formula assignment for Mascope peaks.")
    ap.add_argument("--version", action="version",
                    version=f"%(prog)s {peaky.__version__}")
    ap.add_argument("--env", default=None,
                    help="path to a Mascope .env (else ~/.mascope/.env or $MASCOPE_ENV)")
    ap.add_argument("--workspace", default=None,
                    help="Mascope workspace name/substring/id (else $MASCOPE_WORKSPACE; "
                         "auto-selected only when the token sees exactly one). "
                         "Discover with `peaky list workspaces`. Goes BEFORE the command.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="discover workspaces / datasets / batches / samples")
    pl.add_argument("what", choices=["workspaces", "datasets", "batches", "samples"])
    pl.add_argument("--dataset", default=None, help="dataset name (see `peaky list datasets`)")
    pl.add_argument("--batch", default=None, help="sample-batch name or id (for `samples`)")
    pl.set_defaults(func=cmd_list)

    pa = sub.add_parser("assign", help="assign one sample")
    pa.add_argument("--sample-id", required=True)
    _add_universe_flags(pa, assign=True)
    pa.add_argument("--reagent", default="auto",
                    help="reagent profile: auto | Br | Ur | ... — forces the analyte "
                         "channels + default context ('auto' detects from the sample's "
                         "own server matches and stops when none names a reagent)")
    pa.add_argument("--adducts", nargs="+", default=None,
                    help="explicit analyte adduct channels (overrides --reagent)")
    pa.add_argument("--context", default=None,
                    help="plausibility context (default = the reagent profile's context)")
    pa.add_argument("--reagent-config", default=None,
                    help="JSON/TOML file registering extra reagent profiles")
    pa.add_argument("--ppm", type=float, default=1.0)
    pa.add_argument("--search-ppm", type=float, default=3.0)
    pa.add_argument("--no-cache", action="store_true")
    pa.add_argument("--no-pass2", action="store_true")
    pa.add_argument("--no-pass3", action="store_true")
    pa.add_argument("--no-pass4", action="store_true")
    pa.add_argument("--no-pass5", action="store_true")
    pa.add_argument("--lists", default=None, metavar="ID[,ID]",
                    help="reference lists to activate by id, beside the ones the run's metadata "
                         "unlocks (see `peaky lists show`); else $PEAKY_LISTS")
    pa.add_argument("--output-dir", default=".")
    pa.add_argument("--ts-batch", default=None,
                    help="batch name to load as the time series (optional TS step)")
    pa.add_argument("--ts-dataset", default=None, help="dataset for --ts-batch")
    pa.add_argument("--resolving-power", default="auto", metavar="R|auto|none",
                    help="peak width for the resolvability stamp (how separable each assigned "
                         "peak is from its nearest picked neighbour; a blended peak with no "
                         "isotope / second-channel / series corroboration is capped at "
                         "Candidate). Default 'auto': MEASURE it from this sample's raw profile. "
                         "Give a number to declare it instead, or 'none' to skip the stamp")
    _add_admission_args(pa)
    _add_side_channels_flag(pa)
    _add_corroborate_flag(pa)
    _add_tof_flag_arg(pa)
    _add_sidelobe_flag(pa)
    _add_iso_child_owner_flag(pa)
    _add_stable_ties_flag(pa)
    _add_iso_response_flag(pa)
    _add_iso_merge_flag(pa)
    _add_iso_absence_flags(pa)
    _add_isotope_guard_flag(pa)
    _add_progress_flag(pa)
    pa.set_defaults(func=cmd_assign)

    pb = sub.add_parser("batch", help="assign + cluster + Van Krevelen + report for a whole batch")
    _add_universe_flags(pb, assign=True)
    pb.add_argument("--batch", required=True,
                    help="sample-batch name or id (an exact id or exact name wins; "
                         "a unique substring also works; an ambiguous one is refused, "
                         "never pooled)")
    pb.add_argument("--dataset", default=None, help="dataset (workspace) name")
    pb.add_argument("--reagent", default="auto",
                    help="auto | Br | Ur | NO3 | I | ... ('auto' reads the batch's server "
                         "matches and stops when none names a reagent)")
    pb.add_argument("--reagent-config", default=None,
                    help="JSON/TOML file registering extra reagent profiles")
    pb.add_argument("--context", default=None,
                    help="plausibility context (default = the reagent profile's), e.g. 'clean-chamber' for a "
                         "precursor + oxidant chamber run with no SO2 / NOx / halogen source")
    pb.add_argument("--reference-ions", default=None, metavar="CSV",
                    help="extra formula-certain mass-axis references for this run (a chamber's known products, "
                         "a calibrant it fed): CSV with neutral, channel, identity, grade, anchor, blend_flag "
                         "[, reagent]; joins the reagent's shipped table (sets PEAKY_REFERENCE_IONS)")
    pb.add_argument("--lists", default=None, metavar="ID[,ID]",
                    help="reference lists to activate by id, beside the ones the batch / dataset "
                         "names unlock (see `peaky lists show`); else $PEAKY_LISTS")
    pb.add_argument("--out-dir", default=None,
                    help="base output dir for the versioned run folder. Default: "
                         "$PEAKY_OUTPUT_DIR (set by `peaky setup`, = the workspace's "
                         "output/) else ~/peaky-output")
    pb.add_argument("--ts", default=None,
                    help="cached full-batch TS parquet (else fetched live from the server)")
    pb.add_argument("--subject", default=None, help="optional subject phrase for the VK title")
    pb.add_argument("--no-report", action="store_true", help="skip the PDF report")
    _add_selection_args(pb)
    from peaky.batch import sampling as _SS
    _add_episode_args(pb, default=_SS.EPISODE_DEFAULT)
    from peaky.batch import topup as _TU
    _add_topup_args(pb, default=_TU.BATCH_DEFAULT)
    _add_slice_args(pb)
    _add_admission_args(pb)
    _add_side_channels_flag(pb)
    _add_rolling_flag(pb)
    _add_trace_label_order_flag(pb)
    _add_trace_first_flags(pb)
    _add_corroborate_flag(pb)
    _add_cross_set_strict_flag(pb)
    _add_tof_flag_arg(pb)
    _add_mass_axis_flag(pb)
    _add_sidelobe_flag(pb)
    _add_iso_child_owner_flag(pb)
    _add_stable_ties_flag(pb)
    _add_iso_response_flag(pb)
    _add_iso_merge_flag(pb)
    _add_iso_absence_flags(pb)
    _add_isotope_guard_flag(pb)
    _add_isotopologue_flag(pb)
    _add_tier_calibration_flags(pb)
    pb.add_argument("--jobs", "-j", type=int, default=None,
                    help="assign samples in parallel across N worker processes "
                         "(default: physical cores, capped at the sample count; "
                         "1 = the serial path; env PEAKY_JOBS also honored). Output "
                         "is byte-identical to a serial run.")
    _add_progress_flag(pb)
    _add_record_flag(pb)
    pb.set_defaults(func=cmd_batch)

    pp = sub.add_parser("pool",
                        help="pool many same-chemistry batches (regex) into ONE "
                             "unified ledger + whole-pool report + per-group reports")
    _add_universe_flags(pp, assign=True)
    pp.add_argument("--batches", required=True,
                    help="REGEX over batch names to pool, e.g. "
                         "'HR-CIMS 100-500.*zone' (matches the per-zone batches "
                         "of one mode x range). Passed to the server UNescaped.")
    pp.add_argument("--dataset", default=None, help="dataset (workspace) name")
    pp.add_argument("--reagent", default="auto",
                    help="auto | Br | Ur | NO3 | NO3_15N | I | ... ('auto' reads the pooled "
                         "server matches and stops when none names a reagent)")
    pp.add_argument("--reagent-config", default=None,
                    help="JSON/TOML file registering extra reagent profiles")
    pp.add_argument("--out-name", default=None,
                    help="run-folder label for the unified pool (default: derived "
                         "from the regex)")
    pp.add_argument("--group-by", default="sample_batch_name",
                    help="pooled-peaks column that splits groups for the per-group "
                         "coverage record + per-group reports (default sample_batch_name)")
    pp.add_argument("--out-dir", default=None,
                    help="base output dir for the versioned run folders. Default: "
                         "$PEAKY_OUTPUT_DIR else ~/peaky-output")
    pp.add_argument("--ts", default=None,
                    help="cached pooled TS parquet (must carry --group-by; else "
                         "fetched live for the whole regex)")
    pp.add_argument("--subject", default=None, help="optional subject phrase for the VK title")
    pp.add_argument("--no-report", action="store_true",
                    help="skip every PDF report (assignment + merge only)")
    pp.add_argument("--no-group-reports", action="store_true",
                    help="only the whole-pool report; skip the per-group ones")
    _add_selection_args(pp)
    _add_episode_args(pp, default=_SS.EPISODE_POOL_DEFAULT)
    _add_pool_episode_args(pp)
    from peaky.batch import topup as _TU
    _add_topup_args(pp, default=_TU.POOL_DEFAULT)
    _add_admission_args(pp)
    _add_side_channels_flag(pp)
    _add_rolling_flag(pp)
    _add_trace_label_order_flag(pp)
    _add_tof_flag_arg(pp)
    _add_cross_set_strict_flag(pp)
    _add_mass_axis_flag(pp)
    _add_sidelobe_flag(pp)
    _add_iso_child_owner_flag(pp)
    _add_stable_ties_flag(pp)
    _add_iso_response_flag(pp)
    _add_iso_merge_flag(pp)
    _add_iso_absence_flags(pp)
    _add_isotope_guard_flag(pp)
    _add_isotopologue_flag(pp)
    _add_tier_calibration_flags(pp)
    pp.add_argument("--jobs", "-j", type=int, default=None,
                    help="assign the union in parallel across N worker processes "
                         "(default: physical cores; env PEAKY_JOBS honored)")
    _add_progress_flag(pp)
    pp.set_defaults(func=cmd_pool)

    pr = sub.add_parser("report",
                        help="regenerate figures + PDF report from an existing run folder (offline)")
    pr.add_argument("--run-dir", required=True,
                    help="run folder holding merged_ledger.csv + per_file/")
    pr.add_argument("--reagent", required=True, help="Br | Ur | NO3 | ...")
    pr.add_argument("--ts", required=True, help="full-batch TS parquet")
    pr.add_argument("--batch", default=None,
                    help="batch name for the report title (default: the run manifest's)")
    pr.add_argument("--dataset", default=None,
                    help="dataset name the reference lists are unlocked from (default: the run manifest's)")
    pr.add_argument("--tag", default=None, help="filename token (default: reagent name)")
    pr.add_argument("--run-id", default=None, help="Report ID (default: run-dir basename)")
    pr.add_argument("--generated", default=None, help="generated stamp for the cover")
    pr.add_argument("--subject", default=None)
    pr.set_defaults(func=cmd_report)

    pq = sub.add_parser("mass-qc",
                        help="measure a batch's mass axis against formula-certain reference "
                             "ions: offset, trend, drift, blending -- and the remedy each implies")
    pq.add_argument("--batch", default=None, help="batch id or name (with --dataset)")
    pq.add_argument("--dataset", default=None)
    pq.add_argument("--ts", default=None,
                    help="cached full-batch TS parquet (offline; no credentials needed)")
    pq.add_argument("--reagent", default="NO3",
                    help="reference-ion table: NO3 (default), NO3_15N or Br. "
                         "A '+'-joined combination ('Br+NO3') takes the union of "
                         "both, for a module running a mixed inlet")
    pq.add_argument("--tol-ppm", type=float, default=None,
                    help="trace membership half-window (default 12 ppm; 6 with --orbitrap)")
    pq.add_argument("--probe-ppm", type=float, default=50.0,
                    help="how far from theory to look for each reference ion (default 50)")
    pq.add_argument("--orbitrap", action="store_true",
                    help="fit the wave in (m/z)^-1/2 (frequency) instead of (m/z)^+1/2 (flight "
                         "time), and judge by an Orbitrap's own rules: every usable reference ion "
                         "but the bright ones (reagent / lock-mass ions) calibrates, and the trend "
                         "and offset bars are sized for an Orbitrap (batch/massqc.py)")
    pq.add_argument("--out", default=None, help="directory for mass_qc.csv / mass_qc.json (default .)")
    pq.set_defaults(func=cmd_mass_qc)

    pg = sub.add_parser("gka", help="interactive rotating-GKA HTML from a ledger CSV")
    pg.add_argument("ledger_csv")
    pg.add_argument("-o", "--out", default=None)
    pg.add_argument("--ppm", type=float, default=2.0, help="mass accuracy for band width")
    pg.set_defaults(func=cmd_gka)

    pp = sub.add_parser("publish",
                        help="publish a ledger CSV into Mascope's peak-assignment "
                             "run ledger (run selector / inspector / batch overview)")
    pp.add_argument("ledger_csv", help="a per-sample ledger written by `peaky assign`")
    pp.add_argument("--sample-id", default=None,
                    help="target sample (default: the ledger's own sample_item_id)")
    pp.add_argument("--manifest", default=None,
                    help="run manifest to publish as the run config "
                         "(default: the *_manifest.json beside the ledger)")
    pp.add_argument("--intensity", default="auto", choices=("auto", "height", "area"),
                    help="which intensity to publish. Mascope expects HEIGHTS for "
                         "Orbitrap and AREAS for TOF, and the wrong one silently "
                         "mis-weights this sample in the batch overview; 'auto' "
                         "reads the instrument type off the sample (needs the "
                         "server), so name it explicitly to translate offline.")
    pp.add_argument("--assigned-band", type=float, default=0.75,
                    help="evidence at or above which a row publishes as 'assigned' "
                         "(default 0.75, the in-app engine's own band)")
    pp.add_argument("--candidate-band", type=float, default=0.45,
                    help="evidence at or above which a row publishes as 'candidate' "
                         "(default 0.45, the in-app engine's own band)")
    pp.add_argument("--no-resolve-mechanisms", dest="resolve_mechanisms",
                    action="store_false",
                    help="do not resolve adduct notation to this deployment's "
                         "ionization-mechanism ids. Resolving is the default: the id "
                         "is part of an assignment's verification identity and is "
                         "required by the fit view, so a null one costs more than a "
                         "blank column. Unmappable adducts still publish as null.")
    pp.add_argument("--engine-version", default=None,
                    help="version string to stamp on the run (default: peaky's own)")
    pp.add_argument("--calibration-note", default=None,
                    help="extra text for the run's calibration disclosure")
    pp.add_argument("--import-id", default=None,
                    help="idempotency key; re-use one to resume an interrupted "
                         "upload instead of creating a second run")
    pp.add_argument("--max-rows", type=int, default=1000,
                    help="rows per request (default 1000; the server lowers it if "
                         "the deployment caps tighter)")
    pp.add_argument("--dry-run", action="store_true",
                    help="translate and validate only -- send nothing")
    pp.add_argument("-o", "--out", default=None,
                    help="with --dry-run, write the payload here for inspection")
    pp.set_defaults(func=cmd_publish)

    pb = sub.add_parser("publish-batch",
                        help="publish a `peaky batch` run's merged ledger onto Mascope's "
                             "BATCH ledger, as a batch run (the batch-level run selector)")
    pb.add_argument("run_dir", help="a `peaky batch` output directory (merged_ledger.csv, "
                                    "batch_summary.json, per_file/)")
    pb.add_argument("--batch-id", default=None,
                    help="target sample batch (default: the batch of the run's first "
                         "representative sample, from batch_summary.json)")
    pb.add_argument("--tolerance-ppm", type=float, default=5.0,
                    help="how far a merged m/z may sit from the batch peak it lands on "
                         "(default 5)")
    pb.add_argument("--no-resolve-mechanisms", dest="resolve_mechanisms",
                    action="store_false",
                    help="do not resolve adduct notation to this deployment's "
                         "ionization-mechanism ids. Resolving is the default and here "
                         "it matters more than for a per-sample publish: the server "
                         "measures a row THROUGH its mechanism, so a row without one "
                         "lands nothing.")
    pb.add_argument("--include-candidates", action="store_true",
                    help="also send the merged rows peaky holds Candidate. Off by default: "
                         "a batch row carries no verdict, so in Mascope a Candidate lands "
                         "indistinguishable from an Assigned row. The run's config records "
                         "the sent rows by peaky's tier (published_tiers)")
    pb.add_argument("--engine-version", default=None,
                    help="version string to stamp on the run (default: peaky's own)")
    pb.add_argument("--no-wait", action="store_true",
                    help="return as soon as the server opened the run instead of "
                         "waiting for it to complete")
    pb.add_argument("--dry-run", action="store_true",
                    help="translate and validate only -- send nothing")
    pb.add_argument("-o", "--out", default=None,
                    help="with --dry-run, write the payload here for inspection")
    pb.set_defaults(func=cmd_publish_batch)

    ps = sub.add_parser("setup", help="one-command workspace bootstrap "
                                      "(.env + output/ + verify; run once after install)")
    ps.set_defaults(func=cmd_setup)

    pis = sub.add_parser("install-skill",
                         help="register SKILL.md as a Claude Code skill (~/.claude/skills/peaky/)")
    pis.add_argument("--name", default="peaky",
                     help="skill folder name under the skills dir (default: peaky)")
    pis.add_argument("--dir", default=None, help="skills dir (default: ~/.claude/skills)")
    pis.set_defaults(func=cmd_install_skill)

    pc = sub.add_parser("curate", help="create/rename/copy/move workspaces, datasets, "
                                       "batches, samples (write API; --dry-run to preview)")
    pcs = pc.add_subparsers(dest="verb", required=True)

    def _add_dry(p):
        p.add_argument("--dry-run", action="store_true",
                       help="preview only — record the plan, send nothing")
        p.add_argument("--cookie", default=None,
                       help="session cookie for WRITE endpoints (the server gates "
                            "mutations behind a logged-in session; the bearer token "
                            "only authorizes reads). Else $MASCOPE_SESSION_COOKIE. "
                            "Copy the Cookie header from a logged-in browser request.")

    pct = pcs.add_parser("tree", help="show the workspace/dataset[/batch] hierarchy (read-only)")
    pct.add_argument("--workspace", default=None, help="limit to one workspace")
    pct.add_argument("--deep", action="store_true", help="also list batches under each dataset")
    _add_dry(pct)

    pcw = pcs.add_parser("new-workspace", help="create a workspace")
    pcw.add_argument("name"); pcw.add_argument("--desc", default=None); _add_dry(pcw)

    pcd = pcs.add_parser("new-dataset", help="create a dataset in a workspace")
    pcd.add_argument("--workspace", required=True)
    pcd.add_argument("--name", required=True); pcd.add_argument("--desc", default=None)
    _add_dry(pcd)

    pcb = pcs.add_parser("new-batch", help="create an empty batch in a dataset")
    pcb.add_argument("--workspace", required=True); pcb.add_argument("--dataset", required=True)
    pcb.add_argument("--name", required=True)
    pcb.add_argument("--polarity", required=True, choices=["+", "-", "+-"])
    pcb.add_argument("--desc", default=None); _add_dry(pcb)

    pcc = pcs.add_parser("copy-batch", help="copy a batch (with its samples) into a dataset")
    pcc.add_argument("--workspace", required=True); pcc.add_argument("--dataset", required=True)
    pcc.add_argument("--batch", required=True)
    pcc.add_argument("--to-workspace", default=None, help="target workspace (default: same)")
    pcc.add_argument("--to-dataset", required=True); pcc.add_argument("--name", required=True)
    pcc.add_argument("--desc", default=None); _add_dry(pcc)

    for v in ("copy-samples", "move-samples"):
        pcm = pcs.add_parser(v, help=f"{v.split('-')[0]} sample items into another batch")
        pcm.add_argument("--sample-ids", nargs="+", required=True)
        pcm.add_argument("--to-workspace", required=True)
        pcm.add_argument("--to-dataset", required=True); pcm.add_argument("--to-batch", required=True)
        _add_dry(pcm)

    pcr = pcs.add_parser("rename", help="rename / re-describe a workspace, dataset or batch")
    pcr.add_argument("kind", choices=["workspace", "dataset", "batch"])
    pcr.add_argument("target", help="name or id to rename")
    pcr.add_argument("--workspace", default=None, help="owning workspace (dataset/batch)")
    pcr.add_argument("--dataset", default=None, help="owning dataset (batch)")
    pcr.add_argument("--name", default=None); pcr.add_argument("--desc", default=None)
    _add_dry(pcr)

    pcx = pcs.add_parser("delete-batch", help="delete a batch (needs --yes)")
    pcx.add_argument("--workspace", required=True); pcx.add_argument("--dataset", required=True)
    pcx.add_argument("--batch", required=True)
    pcx.add_argument("--yes", action="store_true", help="confirm the deletion")
    _add_dry(pcx)

    pc.set_defaults(func=cmd_curate)

    pK = sub.add_parser("calibration", help="the tier calibration as a file (offline): pool a core over "
                                            "finished run dirs into a json, show one, compare two")
    pKs = pK.add_subparsers(dest="cal_verb", required=True)
    pKp = pKs.add_parser("pool", help="pool the per-file ledgers of finished run dirs (one reagent and "
                                      "polarity) into a calibration json")
    pKp.add_argument("runs", nargs="+", help="finished batch run dirs")
    pKp.add_argument("--out", required=True, help="the json to write")
    pKp.add_argument("--allow-mixed", action="store_true",
                     help="pool runs of different reagents / polarities / scan ranges anyway (refused by "
                          "default; mixed scan ranges are recorded as their union)")
    pKp.add_argument("--scan-range", default=None, metavar="LO-HI",
                     help="the scan range to record (default: read off the runs' series)")
    pKp.add_argument("--verbose", "-v", action="store_true", help="print the core ions too")
    pKw = pKs.add_parser("show", help="print a calibration json's core and width")
    pKw.add_argument("json")
    pKc = pKs.add_parser("compare", help="two calibration jsons: width ratio (b / a), centre, core overlap")
    pKc.add_argument("a")
    pKc.add_argument("b")
    pKc.add_argument("--json", dest="json_out", action="store_true", help="print the comparison as json")
    pK.set_defaults(func=cmd_calibration)

    pRl = sub.add_parser("relevel", help="the evidence levels of a finished batch run again, offline, "
                                         "optionally with a calibration json (levels only: no re-assignment, "
                                         "no tier stage, no isotope guard)")
    pRl.add_argument("run_dir")
    pRl.add_argument("--out", required=True, help="the new run dir to write (never the run dir itself)")
    _add_tier_calibration_flags(pRl)
    _add_universe_flags(pRl, assign=False)
    pRl.add_argument("--names-only", dest="names_only", action="store_true", default=False,
                     help="re-name the run's levels by the universe rule from its tables/evidence_levels.csv "
                          "alone (no pass B; memory-light): only the 3c-by-name step and the universe columns move")
    pRl.add_argument("--hc0-table", dest="hc0_table", default=None, metavar="DIR",
                     help="an HC0 table dir (hc0_verdicts.csv + hc0_verdicts.json + hc0_row_evidence.csv) stamped "
                          "with this run's run_key: copied into --out/tables and read by the per-row element "
                          "opening (level option row_open)")
    pRl.add_argument("--partner", "--corroborate", dest="partner", action="append", default=None, metavar="RUN_DIR",
                     help="the run's --corroborate partner where it is now (repeatable; replaces the recorded "
                          "sources): re-attached to the levels as the batch attached it. Without it the recorded "
                          "partner is re-attached, and a recorded partner that is not found refuses")
    pRl.add_argument("--without-partner", dest="without_partner", action="store_true", default=False,
                     help="relevel without the run's recorded partner (the same-air cross fact, the partner-"
                          "registered axis span and other-source partners are then not applied; the relevel "
                          "records that it did not re-attach it)")
    pRl.set_defaults(func=cmd_relevel)

    from peaky.lists.universe import cli as _UCLI
    _UCLI.add_parsers(sub)

    pL = sub.add_parser("lists", help="reference-list snapshots: pin (lock), verify, show, import a "
                                      "source offline (the only verb that touches the network)")
    pLs = pL.add_subparsers(dest="verb", required=True)
    pLl = pLs.add_parser("lock", help="(re)write catalog.lock over every snapshot in a catalog directory")
    pLl.add_argument("--dir", default=None, help="catalog directory (default: the bundled data/peaklists)")
    pLv = pLs.add_parser("verify", help="load the catalog with lock verification; exit 1 on a mismatch")
    pLv.add_argument("--dir", default=None, help="catalog directory (default: bundled + the user directory)")
    pLw = pLs.add_parser("show", help="one list's provenance, roles, pinning and species count")
    pLw.add_argument("id")
    pLi = pLs.add_parser("import", help="fetch a source, verify its checksum, write a pinned snapshot")
    pLi.add_argument("source", help="source id (see `peaky lists import --help` epilog)")
    pLi.add_argument("--from-file", default=None,
                     help="an already-downloaded source file (still checksum-verified); no network")
    pLi.add_argument("--dest", default=None,
                     help="destination catalog directory (default: the user directory, $PEAKY_LISTS_DIR "
                          "or ~/.cache/peaky/lists)")
    pLi.add_argument("--bundle", action="store_true",
                     help="write into the bundled data/peaklists instead (a redistributable licence only)")
    pL.set_defaults(func=cmd_lists)

    p2 = sub.add_parser("ms2", help="read MS2 from Mascope (>= 1.8): list what each sample "
                                    "holds, extract energy-resolved spectra -- also per scan, "
                                    "and from a raw file's per-scan metadata -- list an "
                                    "instrument's raw files (read-only); analyze an extracted "
                                    "folder offline")
    p2s = p2.add_subparsers(dest="ms2_verb", required=True)

    p2l = p2s.add_parser("list", help="one row per sample: parents, NCEs, volts, scan counts, "
                                      "and why a sample has no usable MS2")
    who = p2l.add_mutually_exclusive_group(required=True)
    who.add_argument("--batch", default=None, help="sample-batch name or id (every sample in it)")
    who.add_argument("--sample-id", nargs="+", default=None, metavar="ID",
                     help="one or more sample ids")
    p2l.add_argument("--dataset", default=None, help="dataset that holds --batch")
    p2l.add_argument("--max-samples", type=int, default=100,
                     help="refuse to list more samples than this (default 100), to stay clear "
                          "of the server's WAF: " + MS2_LIST_REQUESTS)
    p2l.add_argument("--out", default=None, help="also write every inventory column to this CSV")

    p2e = p2s.add_parser("extract", help="per sample (--sample-id) or raw file (--file): "
                                         "ms2_spectra.parquet/.csv, ms2_parents.csv, "
                                         "ms2_window.csv, ms2_manifest.json (+ ms2_scans.csv, "
                                         "ms2_scan_peaks.parquet per scan) under "
                                         "<out-dir>/ms2/<id>/")
    whose = p2e.add_mutually_exclusive_group(required=True)
    whose.add_argument("--sample-id", nargs="+", default=None, metavar="ID",
                       help="one or more sample ids: the server's averaged spectra")
    whose.add_argument("--file", nargs="+", default=None, metavar="FILE_ID",
                       help="one or more RAW FILE ids (`peaky ms2 files`): the MS2 rebuilt from "
                            "the file's per-scan metadata -- trailers and centroids -- for a "
                            "file the server's MS2 endpoints cannot read (e.g. a targeted-MS2 "
                            "file whose scan filters it garbles)")
    p2e.add_argument("--out-dir", default=None,
                     help="output base (else $PEAKY_OUTPUT_DIR, else ~/peaky-output); files go "
                          "to <base>/ms2/<id>/ and a re-run overwrites them")
    p2e.add_argument("--noise-threshold", type=float, default=3.0,
                     help="the S/N floor of the averaged MS2 centroids (default 3, below the "
                          "SDK's 10, which drops weak fragments a breakdown curve needs; 0 "
                          "returns noise centroids too): the server's with --sample-id, applied "
                          "by peaky with --file")
    p2e.add_argument("--ms1-ppm", type=int, default=1,
                     help="MS1 centroid binning in ppm for the window inventory (default 1; "
                          "--sample-id only: --file averages the file's MS1 scans)")
    p2e.add_argument("--iso-width", type=float, default=None, metavar="W",
                     help="isolation width in Da for the window inventory; replaces the "
                          "server's (or, with --file, the trailer's), and is the only way to "
                          "get one when the server refuses the sample's MS2 summary")
    p2e.add_argument("--no-window", action="store_true",
                     help="skip the isolation-window inventory and its MS1 request (whose "
                          "failure on a sample already skips the window only, keeping its MS2 "
                          "tables)")
    p2e.add_argument("--per-scan", action="store_true",
                     help="with --sample-id: also read the scans behind every spectrum (the "
                          "whole raw file's per-scan metadata, once per sample: "
                          + MS2_METADATA_COST + "; and one time-series request per spectrum, "
                          "1 s apart) -> ms2_scans.csv and ms2_scan_peaks.parquet (the server's "
                          "peaks in every scan); the spectra stay the server's")
    p2e.add_argument("--inclusion-list", nargs="+", action="extend", default=None, metavar="CSV",
                     help="with --file: the method's inclusion list(s) (the Thermo mass-list "
                          "CSV export, or a CSV / xlsx with a 'Precursor (m/z)', 'Mass [m/z]', "
                          "'m/z' or 'mz' column): one list shared by every experiment, or one "
                          "per experiment in event order. Checked against the method (events, "
                          "Full Scan event, NCEs, scan ranges); without it the precursors come "
                          "from readable filters or the scan-range rule")
    p2e.add_argument("--polarity", choices=("+", "-"), default=None,
                     help="with --file: the file's polarity, required when its scan filters are "
                          "garbled (their signs are random). --file asks for no file record: "
                          "`ms2 files --check` writes the listing's sign into the command it "
                          "suggests when the listing has one -- a garbled file's listing reads "
                          "'+-', so there pass the method's sign")
    p2e.add_argument("--metadata-json", default=None, metavar="PATH",
                     help="with one --file: read its /metadata payload from this file (e.g. "
                          "kept by --save-metadata) -- no server, no credentials")
    p2e.add_argument("--save-metadata", action="store_true",
                     help="with --file or --per-scan: keep the /metadata payload as "
                          "ms2_file_metadata.json in the output folder (also when the scans "
                          "cannot be mapped: re-run with --metadata-json)")
    p2e.add_argument("--no-rule-check", action="store_true",
                     help="with --file: do not check the inclusion list against the scan-range "
                          "rule (HighMass = 1.02 x (precursor + width/2) + 20), for a method "
                          "that does not set its scan range by the precursor")
    p2f = p2s.add_parser("files", help="an instrument's raw files in a time range (id, name, "
                                       "length, polarity, processing status); --check reads the "
                                       "per-scan metadata of the files that need it")
    p2f.add_argument("--instrument", required=True, metavar="NAME",
                     help="the instrument's name as the server lists it")
    p2f.add_argument("--since", required=True, metavar="ISO",
                     help="files recorded at or after this time, in UTC (ISO, e.g. "
                          "2026-09-11T10:00; a time with an offset, e.g. +03:00, is converted "
                          "to UTC)")
    p2f.add_argument("--until", default=None, metavar="ISO",
                     help="... and at or before this one, in UTC likewise (default: now)")
    p2f.add_argument("--check", nargs="*", default=None, metavar="FILE_ID",
                     help="read the per-scan metadata of the files that need it (a polarity "
                          "that is not one sign, or a processing status set and other than "
                          "'done'; a file with no status is not flagged), or of the files "
                          "named here: MS2 scans by trailer, headerless scans, filters, events, "
                          "NCEs, isolation widths, and the `ms2 extract` command line. Without "
                          "ids the files the server built no sample from come first, and a "
                          "routine file is never fetched; a file named here is read whatever "
                          "the listing says")
    p2f.add_argument("--max-check", type=int, default=5, metavar="N",
                     help="check at most N files (default 5), named ones included: "
                          + MS2_CHECK_COST)
    p2f.add_argument("--out", default=None, help="also write every listed file to this CSV")
    p2a = p2s.add_parser("analyze", help="offline, on one `ms2 extract` sample folder: "
                                         "fragment readings across energies, breakdown curves "
                                         "and E50, fragment onsets and attribution, figures")
    p2a.add_argument("--run-dir", required=True, metavar="DIR",
                     help="one `ms2 extract` sample folder (ms2_spectra.parquet, "
                          "ms2_parents.csv, ms2_window.csv, ms2_manifest.json)")
    p2a.add_argument("--ion", action="append", default=[], metavar="MZ=FORMULA",
                     help="a window ion, e.g. 137.1323=C10H17+ (repeat it); a window's ions "
                          "are the named ions inside its isolation window, its target the one "
                          "at the located precursor -- never guessed")
    p2a.add_argument("--ions", default=None, metavar="CSV",
                     help="window ions from a CSV with a 'formula' column (and optionally 'mz', "
                          "'adduct', the ion form it was made by, e.g. [M+NH4]+, and 'group': "
                          "rows sharing a group cell -- or, with none, an 'mz' cell -- are rival "
                          "formulas of one ion, see --rival)")
    p2a.add_argument("--rival", action="append", default=[], metavar="MZ=F1,F2",
                     help="rival formulas of ONE ion, e.g. 315.106=C8H28^NO4Si4+,C10H20^NO10+ "
                          "(repeat for another ion; or rows sharing a 'group' cell of the "
                          "--ions CSV; a formula --ion / --ions names is that ion): MS1 cannot "
                          "tell them apart, so its window is read once per rival and on decoys, "
                          "and ms2_arbitration.csv says which one the MS2 products support. The "
                          "other tables read the one named first")
    p2a.add_argument("--rival-ppm", type=float, default=None, metavar="PPM",
                     help="rivals may lie this far apart (default: within the reading "
                          "tolerance, --tol-ppm / --tol-mda; at most "
                          f"{AR_RIVAL_PPM_MAX:g} ppm): for an m/z axis known to read worse")
    p2a.add_argument("--pick-supported", action="store_true",
                     help="read every table with the rival the arbitration supports (in every "
                          "window of its group that reaches a verdict) instead of the one "
                          "named first -- as the run with it alone named, recalibrated on its "
                          "own precursor: where its support is read on another rival's "
                          "calibration (read_on), the tables may not show its products (said)")
    p2a.add_argument("--adduct", default=None, metavar="LABEL",
                     help="the ion form of every named ion with no 'adduct' cell, e.g. "
                          "'[M+NH4]+' (an ion that cannot be it is left to --reagent, else read "
                          "with no adduct, said). With an adduct the products are read as "
                          "channels (ms2_channels.csv) and each ion gets a binding class "
                          "(ms2_classes.csv)")
    p2a.add_argument("--reagent", default=None, metavar="PROFILE",
                     help="a reagent profile (e.g. NH4_15N, Ur, NO3_15N, NO3, Br; NO3+Br for a "
                          "mix): each named ion with no adduct otherwise takes one of the "
                          "profile's ion forms it can be -- a form that adds a reagent group "
                          "first (the reagent's own adduct first), then one leaving a "
                          "closed-shell M (said when it is [M+H]+ / [M-H]- by elimination); a "
                          "profile or --adduct of the other charge is refused")
    gate = p2a.add_mutually_exclusive_group()
    gate.add_argument("--k-max", type=int, default=None, metavar="K",
                      help="read every loss of up to K molecules, ungated (3 = the strict "
                           "default of the core). Without it: k_max 4, a fourth piece kept "
                           "only on a ladder (the same ion's previous step is read)")
    gate.add_argument("--no-ladder-k4", action="store_true",
                      help="strict k_max 3: no fourth loss piece, not even on a ladder")
    p2a.add_argument("--tol-ppm", type=float, default=5.0, help="reading window, ppm (default 5)")
    p2a.add_argument("--tol-mda", type=float, default=0.3,
                     help="absolute floor of the reading window, mDa (default 0.3)")
    p2a.add_argument("--gas-mass", type=float, default=28.0061,
                     help="collision gas mass for E_cm, Da (default 28.0061, N2: an assumption)")
    p2a.add_argument("--iso-width", type=float, default=None, metavar="W",
                     help="isolation width in Da (replaces the one `ms2 extract` used; needed "
                          "for co-isolates when the server refused the summary)")
    p2a.add_argument("--mass-offset-ppm", type=float, default=None, metavar="PPM",
                     help="the folder's m/z axis offset (negative: the axis reads low): the "
                          "located precursors and the MS1 window are read through it before "
                          "a named ion is matched (replaces the offset an `ms2 extract --file` "
                          "manifest records; a server folder records none)")
    p2a.add_argument("--bootstrap", type=int, default=1000, metavar="N",
                     help="resamples of each E50's interval, drawn over the scans within each "
                          "energy (default 1000; 0 = none; else at least 100). Needs the "
                          "per-scan tables "
                          "(`ms2 extract --per-scan` or `--file`): without them the folder "
                          "is analysed as before, with no replicate statistics")
    p2a.add_argument("--keep-harmonics", action="store_true",
                     help="debugging: read Orbitrap harmonic ghosts (a line's 2f / 3f images at "
                          "m/z / 4, m/z / 9) as any peak instead of as no formula")
    p2a.add_argument("--no-figures", action="store_true",
                     help="skip the per-window breakdown_<parent>.png")
    p2a.add_argument("--out-dir", default=None, metavar="DIR",
                     help="where to write (default: the --run-dir folder itself)")
    p2.set_defaults(func=cmd_ms2)

    _add_replay_parser(sub)

    pm = sub.add_parser("mcp", help="run peaky as an MCP server (ChatGPT Developer "
                                    "Mode / Claude Desktop / Cursor)")
    pm.add_argument("--host", default="127.0.0.1",
                    help="bind host (default 127.0.0.1; a tunnel/ngrok exposes it to ChatGPT)")
    pm.add_argument("--port", type=int, default=8765, help="bind port (default 8765)")
    pm.add_argument("--transport", default="streamable-http",
                    choices=("streamable-http", "sse", "stdio"),
                    help="MCP transport (default streamable-http = ChatGPT connectors; "
                         "stdio for local Claude Desktop)")
    pm.set_defaults(func=cmd_mcp)

    return ap


def _workspace_root() -> str:
    """The clone/workspace root (holds .env.example + the package). Falls back to
    the cwd for a non-editable install where the package isn't next to the repo."""
    from peaky import paths
    repo = os.path.dirname(paths.PKG_ROOT)  # parent of peaky/ == the clone root
    if not os.path.exists(os.path.join(repo, ".env.example")) \
            and os.path.exists(os.path.join(os.getcwd(), ".env.example")):
        return os.getcwd()
    return repo


def resolve_out_dir(explicit: str | None) -> str:
    """Output base for a batch run. Precedence: --out-dir > $PEAKY_OUTPUT_DIR (set in
    .env by `peaky setup`, pointing at the workspace's output/) > ~/peaky-output."""
    if explicit:
        return os.path.expanduser(explicit)
    from peaky.io import io_mascope as IO
    if os.environ.get("PEAKY_REPLAY_DIR"):    # a replay reads no .env (and so no token)
        return os.path.expanduser(os.environ.get("PEAKY_OUTPUT_DIR") or "~/peaky-output")
    try:                                  # make PEAKY_OUTPUT_DIR from .env visible
        from dotenv import load_dotenv
        load_dotenv(IO._find_env())
    except Exception:
        pass
    return os.path.expanduser(os.environ.get("PEAKY_OUTPUT_DIR") or "~/peaky-output")


def cmd_setup(args) -> None:
    """One-command workspace bootstrap: create .env, point outputs at output/, verify
    the install (+ connection if creds are set), and print where everything is."""
    import shutil

    import peaky
    from peaky.io import io_mascope as IO

    repo = _workspace_root()
    env_path = os.path.join(repo, ".env")
    example = os.path.join(repo, ".env.example")
    out_dir = os.path.join(repo, "output")

    created = False
    if not os.path.exists(env_path):                       # 1. .env from the template
        if os.path.exists(example):
            shutil.copyfile(example, env_path); created = True
        else:
            open(env_path, "a").close()
    body = open(env_path).read()
    # 2. outputs -> workspace output/. Match an ACTIVE assignment line: the
    # .env.example template carries a commented "# PEAKY_OUTPUT_DIR=" and a
    # substring test sees it, so the real line was never written.
    if not any(l.split("=", 1)[0].strip() == "PEAKY_OUTPUT_DIR"
               for l in body.splitlines()
               if l.strip() and not l.strip().startswith("#")):
        with open(env_path, "a") as fh:
            fh.write(f"\n# Where run outputs go (this workspace's output/ folder).\n"
                     f"PEAKY_OUTPUT_DIR={out_dir}\n")
    os.makedirs(out_dir, exist_ok=True)

    print(f"peaky {peaky.__version__} — import OK.")       # 3. verify install
    try:                                                   # 4. connection check (if creds)
        from dotenv import load_dotenv
        load_dotenv(env_path)
    except Exception:
        pass
    conn = "not set yet — edit .env (step 1)"
    if os.environ.get("MASCOPE_URL") and os.environ.get("MASCOPE_ACCESS_TOKEN"):
        try:
            ws = IO.list_workspaces()           # no workspace binding needed
            conn = f"connected — {len(ws)} workspace(s) visible"
        except Exception as e:
            conn = f"creds present but connection failed ({type(e).__name__})"

    print(f"""
Peaky workspace ready:  {repo}/
    .env              your Mascope creds (URL + token){'   <- CREATED, edit it' if created else ''}
    output/           all run outputs land here  (PEAKY_OUTPUT_DIR)
    peaky/  scripts/  the package + helper scripts
    SKILL.md          Claude Code skill instructions (run `peaky install-skill`)
    docs/             ARCHITECTURE / ASSIGNMENT / OUTPUTS / ROADMAP

Credentials: {conn}

Next steps:
  1. edit .env   -> MASCOPE_URL + MASCOPE_ACCESS_TOKEN (from the Mascope web app)
  2. peaky list workspaces
     peaky --workspace "<ws>" list datasets
     peaky --workspace "<ws>" list batches --dataset "<dataset>"
  3. peaky --workspace "<ws>" batch --batch "<name>" --dataset "<dataset>" --reagent <Br|Ur|NO3|...>
     -> a versioned run folder under output/ (ledger + figures + PDF report)
     (one sample only? peaky assign --sample-id <ID> --reagent <Br|Ur|...>)
  4. driving with Claude Code? run `peaky install-skill` once, then just ask:
     "assign formulas for batch <name> with the bromide reagent\"""")


def cmd_install_skill(args) -> None:
    # offline: register SKILL.md as a Claude Code skill at ~/.claude/skills/<name>/.
    # Copy (not symlink) so it works cross-platform with no admin / Developer Mode,
    # and stays lean (just SKILL.md, not the whole repo like a clone-symlink).
    import shutil

    src = Path(_workspace_root()) / "SKILL.md"
    if not src.is_file():
        sys.exit(f"SKILL.md not found at {src}. Run `peaky install-skill` from a "
                 "source checkout (git clone + pip install -e .).")
    skills_dir = Path(args.dir).expanduser() if args.dir \
        else Path.home() / ".claude" / "skills"
    dest = skills_dir / args.name
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest / "SKILL.md")
    print(f"Installed skill {args.name!r} -> {dest / 'SKILL.md'}")
    print("Restart Claude Code to pick it up. Re-run after editing SKILL.md.")


def _add_record_flag(p) -> None:
    """`--record [DIR]` (batch): record every server answer the run reads, for an
    offline `peaky replay` (peaky/io/replay.py, docs/REPLAY.md). OFF by default."""
    p.add_argument("--record", nargs="?", const="auto", default=None, metavar="DIR",
                   help="record every server answer the run reads (and the run's arguments) so "
                        "`peaky replay <run dir>` can rerun it offline: into <run dir>/replay/, or "
                        "into DIR. Off by default (env PEAKY_RECORD_DIR=auto|DIR does the same)")


def _add_replay_parser(sub) -> None:
    pr = sub.add_parser("replay", help="rerun a recorded batch run offline, from its record "
                                       "(`peaky batch --record`); no server, no credentials")
    pr.add_argument("run_dir", help="the recorded run folder (holds replay/, run_manifest.json, "
                                    "batch_summary.json)")
    pr.add_argument("--samples", nargs="+", default=None, metavar="ID",
                    help="replay only these sample ids (comma- or space-separated): the cover is "
                         "not recomputed, the batch noise edge is preset from batch_summary.json "
                         "and the residual stage is off")
    pr.add_argument("--jobs", "-j", type=int, default=None,
                    help="worker processes (default: the recorded run's)")
    pr.add_argument("--lenient", action="store_true",
                    help="count a call the record does not hold, where the run's own handler takes "
                         "the failure (batch_summary.json['replay'] lists them), instead of stopping "
                         "at the first; a miss no handler takes -- a merge-only file result, the "
                         "batch series -- still stops the run")
    pr.add_argument("--from", dest="record_dir", default=None, metavar="DIR",
                    help="the record dir (default <run_dir>/replay)")
    pr.add_argument("--out-dir", default=None,
                    help="base for the new run folder (default: beside run_dir)")
    pr.add_argument("--no-report", action="store_true", help="skip the PDF report")
    pr.add_argument("--merge-only", action="store_true",
                    help="do not assign the files again: serve each file's recorded assignment "
                         "result and rerun only the batch stages around them (selection, pooled tier "
                         "calibration, merge, figures)")
    pr.set_defaults(func=cmd_replay)


def cmd_replay(args) -> None:
    """Offline rerun of a recorded batch (peaky/io/replay.py): never asks for
    credentials, never opens a connection."""
    from peaky.io import replay as RP

    samples = [x for v in (args.samples or []) for x in str(v).split(",") if x.strip()] or None
    try:
        out = RP.replay_run(args.run_dir, samples=samples, jobs=args.jobs, lenient=args.lenient,
                            out_dir=args.out_dir, record_dir=args.record_dir,
                            report=False if args.no_report else None, merge_only=args.merge_only)
    except RP.ReplayMiss as m:
        sys.exit(f"\nREPLAY MISS: {m}\n  The record does not hold an answer this run asked for; "
                 "the run stopped. --lenient counts misses a handler takes instead.")
    except RP.ReplayCorrupt as c:
        sys.exit(f"\nREPLAY RECORD DAMAGED: {c}")
    except RP.ReplayRefused as c:
        sys.exit(f"\nREPLAY REFUSED: {c}")
    except RP.ReplayCacheAccess as c:
        sys.exit(f"\nREPLAY TOUCHED THE DISK CACHE: {c}")
    r = out["replay"]
    if not r or r.get("n_served") is None:
        sys.exit(f"\nREPLAY INCOMPLETE: {out.get('run_dir')} holds no replay record in batch_summary.json; "
                 "the run did not say what it served, so its outputs are not confirmed")
    print(f"\n[replay] done -> {out['run_dir']} ({r.get('mode')}: {r.get('n_served')} answers served, "
          f"{r.get('n_miss')} missed)")
    if r.get("lists_differ") and not args.lenient:
        sys.exit("\nREPLAY DIFFERS: the run activated other reference lists than the recorded run "
                 f"({r['lists_differ']}); the outputs are written but are not the recorded run's")


def _force_utf8_io() -> None:
    """Make stdout/stderr emit UTF-8 regardless of the host console codepage, so a
    non-ASCII character in any output never crashes the CLI with UnicodeEncodeError
    on a legacy Windows console (cp1252). Defensive: reagent labels are ASCII, but
    figure titles / formulas printed elsewhere may still carry unicode."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):       # detached / non-text stream
                pass


def main(argv=None) -> int:
    _force_utf8_io()
    args = build_parser().parse_args(argv)
    if args.env:
        os.environ["MASCOPE_ENV"] = os.path.expanduser(args.env)
    if args.workspace:
        os.environ["MASCOPE_WORKSPACE"] = args.workspace
    if getattr(args, "record", None):
        from peaky.io import replay as RP
        if args.record != RP.RECORD_AUTO:
            try:                                          # a record is written by one run only
                RP.check_record_dir(args.record)
            except RP.RecordExists as e:
                print(f"\nRECORD REFUSED: {e}", file=sys.stderr)
                return 2
        os.environ["PEAKY_RECORD_DIR"] = args.record     # peaky/io/replay.py: connect() records
    return _run_guarded(lambda: args.func(args))


if __name__ == "__main__":
    sys.exit(main())
