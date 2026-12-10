"""Standard PDF report for a cover-selected batch assignment run.

Assembles the assignment findings into one PDF per batch: cover + headline,
the claims (what each formula lets you say -- identified / neutral / ion /
tentative, with the reagent and not-assessed buckets beside them -- by row and
by signal, beside the tier), coverage stats (assigned vs unassigned,
by count AND signal), composition / full Van Krevelen, analyte families,
correlated-cluster TS figures, and methods.

ITERABLE BY DESIGN: the report is an ordered list of SECTIONS, each a function
`section(ctx, pdf)` that draws one or more pages. To change the report, edit /
reorder / add a section function and list it in SECTIONS — nothing else couples.
`ctx` is a dict loaded once by `load_context()` from the run's on-disk artifacts
(merged_ledger.csv, per_file/*, the figures, *_summary.json), so a section just
reads what it needs and degrades gracefully when an artifact is missing.

Pure matplotlib (PdfPages) — no new dependencies, no web stack. Build with
`build(out_dir, tag=..., label=..., ts_path=...)`.
"""
from __future__ import annotations

import glob
import json
import os
import textwrap

import numpy as np
import pandas as pd

from peaky import paths as PT
from peaky.assignment import reflists as RL
from peaky.assignment.levels import scale as _SC   # the level / claim colours

__version__ = "0.1.11"  # the levels page: rule = legacy keeps the pre-universe 3c with no universe installed; 0.1.10: 2c, not 3c, is the top assigned level; the claims header: 3c on 4b or 4a; 0.1.9: the 3c words read the universe rule (claims + levels pages); 0.1.8: load_context reads the five series columns it uses; 0.1.7: NH4 tracking a tag (Read me words); 0.1.6: the 4a words by fact family (claims page); 0.1.5: the level / claim colours come from levels.scale; 0.1.4: the no-level note counts record-made rows apart (levels.records); 0.1.3: per-file ledgers read through targeted.merge_view; unsearched rows leave the role
#                         tables; the mass-defect QC ledger is a full file's when there is one
# 0.1.2: the residual / episode text reads the coverage rule's S/N; a coverage-rule bullet
# 0.1.1: the scrutiny page reads the run's context profile (batch_summary context_flags)

A4 = (8.27, 11.69)                       # portrait inches
INK = "#222222"
GREY = "#777777"


#: the reference-list rescue's mass window (ppm) and the 'near-0-ppm' band its
#: chance level is quoted for
REFLIST_TOL_PPM = 4.0
REFLIST_NEAR_PPM = 1.0
#: the shifts (ppm) of the chance null: the same unexplained m/z set moved well
#: outside the match window, still inside the same dense formula space
REFLIST_NULL_SHIFTS_PPM = (-40.0, -25.0, -15.0, 15.0, 25.0, 40.0)


def reflist_chance(mz_values, lists, adducts, *, tol_ppm: float = REFLIST_TOL_PPM,
                   near_ppm: float = REFLIST_NEAR_PPM,
                   shifts=REFLIST_NULL_SHIFTS_PPM) -> dict:
    """{shift ppm: matches within `near_ppm`} when the reference-list mass match
    (reflists.match_by_mass, the rescue's own call) is re-run on `mz_values`
    moved by each shift: the number of near-0-ppm matches a peak set of this
    size and mass distribution gets by chance against these lists and adducts.
    An unexplained set is the peaks no formula fitted, so on a dense spectrum it
    can match LESS often than chance; only this null says which."""
    out = {}
    for s in shifts:
        res = RL.match_by_mass([float(m) * (1.0 + float(s) * 1e-6) for m in mz_values],
                               lists, adducts, tol_ppm=tol_ppm)
        out[float(s)] = int(sum(abs(r["ppm"]) <= near_ppm for r in res))
    return out


def _reflist_chance_text(n_near: int, null: dict, *, near_ppm: float = REFLIST_NEAR_PPM) -> str:
    """The sentence comparing the observed near-0-ppm matches with the shifted null
    (`reflist_chance`); '' without a null."""
    if not null:
        return ""
    vals = sorted(int(v) for v in null.values())
    lo, hi, med = vals[0], vals[-1], float(np.median(vals))
    sh = sorted({abs(float(s)) for s in null})
    span = f"±{sh[0]:g}-{sh[-1]:g} ppm" if len(sh) > 1 else f"±{sh[0]:g} ppm"
    rng = f"{lo}" if lo == hi else f"{lo}-{hi}"
    if n_near > hi:
        verdict = (f"exceed that chance level ({n_near / med:.1f}x its median)" if med > 0
                   else "exceed that chance level")
    elif n_near >= lo:
        verdict = "are within that chance level: a match here is no evidence by itself"
    else:
        verdict = "are below that chance level: a match here is no evidence by itself"
    return (f"Chance level: the same unexplained peaks shifted by {span} give {rng} matches within "
            f"{near_ppm:g} ppm; the {n_near} observed near-0-ppm matches {verdict}.")


# ---------------------------------------------------------------------------
# context: load everything the report needs, once
# ---------------------------------------------------------------------------
def _code_text(version, git: dict | None) -> str:
    """'peaky <version> · git <short sha>' -- the sha only when there is one, with
    '+modified' when the checkout had uncommitted changes."""
    out = f"peaky {version}" if version else "peaky"
    commit = (git or {}).get("commit")
    if commit:
        out += f" · git {str(commit)[:7]}" + ("+modified" if (git or {}).get("dirty") else "")
    return out


def _skill_version(out_dir: str | None = None) -> str:
    """The code the cover names: the package version (peaky.__version__, the
    pyproject / installed metadata) and the git commit only when the package is a
    git checkout. A run folder's run_manifest.json names the code that ASSIGNED
    the run; when a report is regenerated by other code, both are named."""
    import peaky
    from peaky.reporting import provenance as PV
    here = _code_text(getattr(peaky, "__version__", None),
                      PV.git_info(os.path.dirname(os.path.abspath(__file__))))
    code = {}
    if out_dir:
        try:
            with open(os.path.join(out_dir, "run_manifest.json"), encoding="utf-8") as fh:
                code = (json.load(fh) or {}).get("code") or {}
        except (OSError, ValueError, AttributeError):
            code = {}
    if not (isinstance(code, dict) and code.get("package_version")):
        return here
    run = _code_text(code.get("package_version"), code.get("git") or {})
    return run if run == here else f"assigned by {run} · report by {here}"


def load_context(out_dir: str, *, tag: str, label: str, ts_path: str | None = None,
                 generated: str = "", batch_name: str | None = None,
                 dataset: str | None = None,
                 run_id: str | None = None) -> dict:
    from peaky.chem import chemistry as C
    out_dir = os.path.expanduser(out_dir)
    RP = PT.run_paths(out_dir)
    FIG, TAB = RP.figures, RP.tables       # MUST mirror the writers (clustering/analyte_viz)
    ctx: dict = {"out_dir": out_dir, "fig_dir": FIG, "tag": tag, "label": label,
                 "fig": {}, "generated": generated, "version": _skill_version(out_dir),
                 "batch_name": batch_name, "dataset": dataset, "run_id": run_id}

    merged = pd.read_csv(f"{out_dir}/merged_ledger.csv")
    if "evidence_level" in merged.columns:     # docs/EVIDENCE_LEVELS.md; absent on older runs
        from peaky.assignment import evidence as _EV
        from peaky.reporting import report as _R
        # the level token NA (not assessed) is literal: the default parser reads it
        # as NaN, so the column is re-read as written; `scale_view` also restores it
        # from the claim and reads a run levelled before the scale (unknown letters
        # read as no level, the claims re-read on this scale)
        literal = pd.read_csv(f"{out_dir}/merged_ledger.csv", usecols=["evidence_level"], dtype=str,
                              keep_default_na=False)["evidence_level"]
        merged["evidence_level"] = merged["evidence_level"].astype(object).where(literal.ne("NA").values, "NA")
        merged, info = _R.scale_view(merged)
        ctx["levels_info"] = info
        ctx["evidence_levels"] = _EV.summarize(merged["evidence_level"])
        # the claim each merged row makes (evidence.claim_class, C13): stored on a run
        # made after the column existed, else read off the level. Every merged row
        # has one; the tier beside it is a separate verdict.
        cl = pd.Series([_EV.claim_class(v) for v in merged["evidence_level"]],
                       index=merged.index, dtype=object)
        if "claim" in merged.columns:
            cl = merged["claim"].astype(object).where(merged["claim"].notna(), cl)
        merged["claim"] = cl
        ctx["claims"] = _EV.summarize_claims(cl)
        row = _claim_row(merged)
        ctx["claim_by_tier"] = {r: _EV.summarize_claims(cl[row == r]) for r in _claim_rows(row)}
        ctx["claim_of_pair"] = dict(zip(zip(merged["neutral_formula"].astype(str),
                                            merged["adduct"].astype(str)), cl))
        ctx["n_unlevelled"] = int(merged["evidence_level"].isna().sum())
    ctx["merged"] = merged
    ctx["n_m0"] = len(merged)
    ctx["tiers"] = merged["tier"].value_counts().to_dict()
    u = merged.drop_duplicates("neutral_formula").copy()
    ctx["n_neutrals"] = len(u)
    # composition by CHO/CHON/CHOS backbone (Si/F/halogen folded in); a carbon-free
    # neutral (a reagent ion's own reading, an inorganic acid) is its own class
    from peaky.batch import composition as CMP
    ctx["composition"] = u["neutral_formula"].map(CMP.composition_class).value_counts().to_dict()
    # heteroatom side-counts (additions to the backbone)
    cnt = u["neutral_formula"].map(lambda f: C.parse_formula(str(f)))
    ctx["hetero"] = {
        "Si-bearing": int(cnt.map(lambda c: c.get("Si", 0) > 0).sum()),
        "F-bearing": int(cnt.map(lambda c: c.get("F", 0) > 0).sum()),
        "Cl/Br in neutral": int(cnt.map(lambda c: c.get("Cl", 0) + c.get("Br", 0) > 0).sum()),
    }
    # match score per tier + adduct-channel breakdown (assignment-quality page)
    if "ion_score" in merged.columns:
        gs = merged.groupby("tier")["ion_score"].mean()
        ctx["score_by_tier"] = {t: float(gs[t]) for t in gs.index}
    ctx["adduct_counts"] = merged["adduct"].value_counts().to_dict()   # actual channels
    if "admitted_by" in merged.columns:   # admission provenance (persistence path)
        ctx["n_admitted_occurrence"] = int((merged["admitted_by"] == "occurrence").sum())
    # the selected sample NAMES (timestamps), not just ids
    ss = f"{TAB}/selected_samples.csv"
    if os.path.exists(ss):
        s = pd.read_csv(ss)
        name = s["sample_item_name"] if "sample_item_name" in s.columns else s["sample_item_id"]
        ctx["samples"] = list(zip(name.astype(str), s.get("role", pd.Series([""] * len(s))).astype(str)))

    # per-file pooled role breakdown (count + signal) + the explained m/z set
    # Each per-file ledger is read as the batch reads it (targeted.merge_view: a targeted pick's rows
    # outside its target units are 'unsearched', a full file's ledger is itself), and the pooled role
    # tables count only the rows some run searched: a targeted file's unsearched peaks are neither
    # assigned nor unexplained, and counting them would dilute every share below.
    from peaky.assignment import ledger as _L
    from peaky.assignment import targeted as _TGT
    rows, rep_ids, full_rows = [], [], []
    for f in sorted(glob.glob(f"{out_dir}/per_file/*_ledger.csv")):
        rep_ids.append(os.path.basename(f).replace("_ledger.csv", ""))
        d = _TGT.merge_view(pd.read_csv(f))
        d["h"] = pd.to_numeric(d.get("height"), errors="coerce").fillna(0)
        rows.append(d)
        if _TGT.TAGGED_COL not in d.columns:
            full_rows.append(d)
    ctx["n_files"] = len(rows)
    ctx["rep_ids"] = rep_ids
    if rows:
        a = pd.concat(rows, ignore_index=True)
        if "role" in a.columns:
            a = a[a["role"].astype(str) != _L.ROLE_UNSEARCHED]
        ctx["role_count"] = a["role"].value_counts().to_dict()
        # the persistence path's ACTIVITY is per file: the merge keeps the highest
        # tier then score, so an occurrence-admitted row almost always loses to a
        # height-admitted one in the same bin, and the merged count (0-3 on real
        # batches) under-reports per-file admissions (14-63) by an order of
        # magnitude -- on one batch it suppressed the cover line entirely.
        if "admitted_by" in a.columns:
            ctx["n_admitted_occurrence_files"] = int((a["admitted_by"] == "occurrence").sum())
        # the BRIGHTEST selected-sample full ledger (max total height) — the
        # mass-defect / mass-error QC figure (qc_massdefect) reads it whole (all
        # roles incl iso_child + unexplained), not the M0-only merged ledger. A
        # full file's when the batch has one: a targeted pick searched a few units
        # only, and its figure would be mostly unsearched peaks.
        ctx["bright_ledger"] = max(full_rows or rows, key=lambda r: float(r["h"].sum()))
        ctx["role_signal"] = {k: float(v) for k, v in a.groupby("role")["h"].sum().items()}
        # signal share split into analyte (M0+iso) / reagent / unexplained — for an
        # honest "explained" headline: a Br- spectrum is mostly the reagent ion, so
        # "98% explained" must not read as "98% analyte characterised".
        rs = ctx["role_signal"]; rtot = sum(rs.values()) or 1.0
        ctx["role_signal_frac"] = {
            "analyte": (rs.get("M0", 0) + rs.get("iso_child", 0)) / rtot,
            "reagent": rs.get("reagent", 0) / rtot,
            "unexplained": (rs.get("unexplained", 0) + rs.get("artifact", 0)) / rtot}
        # per-neutral summed M0 signal (drives signal-weighted composition + findings)
        if "neutral_formula" in a.columns:
            m0a = a[a["role"] == "M0"]
            ns = m0a.groupby(m0a["neutral_formula"].astype(str))["h"].sum()
            ctx["neutral_signal"] = {k: float(v) for k, v in ns.items()
                                     if k and k != "nan"}
            # ... and per (neutral, adduct) reading: the Assigned-only composition
            if "adduct" in m0a.columns:
                rs = m0a.groupby([m0a["neutral_formula"].astype(str), m0a["adduct"].astype(str)])["h"].sum()
                ctx["reading_signal"] = {(n, ad): float(v) for (n, ad), v in rs.items()
                                         if n and n != "nan"}
        ctx["expl_mz"] = np.sort(a.loc[a["role"].astype(str) != "unexplained",
                                       "mz"].dropna().to_numpy())
        ctx["_flag_ev_src"] = a          # kept for scrutiny-evidence enrichment below
        # isotopes confirmed per (neutral, channel) — union of isotopologue labels
        # across the selected files (each M0 row carries an `isotopologues`
        # JSON list of {label, score, peak_id}). Feeds the assignment appendix.
        iso_by_channel: dict = {}
        if "isotopologues" in a.columns:
            m0i = a[a["role"] == "M0"]
            for nf, ad, raw in zip(m0i["neutral_formula"].astype(str),
                                   m0i["adduct"].astype(str), m0i["isotopologues"]):
                if not (isinstance(raw, str) and raw.strip().startswith("[")):
                    continue
                try:
                    labs = [d.get("label") for d in json.loads(raw)]
                except Exception:
                    labs = []
                labs = [str(l) for l in labs if l]
                if labs:
                    iso_by_channel.setdefault((nf, ad), set()).update(labs)
        ctx["iso_by_channel"] = iso_by_channel
        # max observed intensity (cps) per (neutral, channel): the brightest M0
        # height for that channel across the selected files. Heights live in
        # the per-file ledgers (not the m/z-only merged ledger), so pool them here.
        if {"neutral_formula", "adduct"} <= set(a.columns):
            _m0h = a[a["role"] == "M0"]
            if len(_m0h):
                mh = _m0h.groupby([_m0h["neutral_formula"].astype(str),
                                   _m0h["adduct"].astype(str)])["h"].max()
                ctx["max_h_by_channel"] = {(nf, ad): float(v)
                                           for (nf, ad), v in mh.items()}
        # mass error (ppm) by category for the accuracy plot
        if "ppm_error" in a.columns:
            m0 = a[a["role"] == "M0"]
            pbc = {}
            for t in ("Assigned", "Candidate"):
                v = m0[m0.get("tier") == t]["ppm_error"].dropna().tolist()
                if v:
                    pbc[t] = v
            iso = _iso_ppm(rows)
            if iso:
                pbc["isotopologue"] = iso
            ctx["ppm_by_cat"] = pbc
        if "adduct" in a.columns:                     # signal share per ion channel
            asig = a[a["role"] == "M0"].groupby("adduct")["h"].sum()
            tot = float(asig.sum()) or 1.0
            ctx["adduct_signal"] = {k: float(v) / tot for k, v in asig.items()}
        if ctx.get("claim_of_pair") and {"neutral_formula", "adduct"} <= set(a.columns):
            ctx.update(_claim_signal(a, merged, ctx["claim_of_pair"]))

        # REFERENCE-LIST prior: unlock literature peaklists from the run's context
        # (batch-name/label metadata) through the same one-step `activate` the
        # assigning entry points use, then (1) corroborate Candidate-tier neutrals
        # by formula membership and (2) rescue UNEXPLAINED peaks by mass under the
        # actual reagent adducts. Soft + provenance-tagged; never overrides a tier.
        try:
            lists, tags = RL.activate(ctx.get("batch_name") or "", ctx.get("dataset") or "",
                                      ctx.get("label") or "")
            if lists:
                cand = merged.loc[merged.get("tier") == "Candidate", "neutral_formula"].dropna()
                corr = RL.match_assigned(cand.unique(), lists)
                adducts = list(ctx.get("adduct_counts", {}).keys()) or ["[M-H]-"]
                un_mz = a.loc[a["role"] == "unexplained", "mz"].dropna()
                un_mz = sorted(set(round(float(x), 5) for x in un_mz))
                rescue = RL.match_by_mass(un_mz, lists, adducts, tol_ppm=REFLIST_TOL_PPM)
                by_id = {L.id: L for L in lists}            # attach compound names (contaminants)
                for m in rescue:
                    nm = (by_id.get(m["list"]).meta_of or {}).get(m["formula"], {})
                    m["name"] = nm.get("name", "")
                ctx["reflist"] = {
                    "tags": sorted(tags), "lists": [L.id for L in lists],
                    "cites": [L.cite() for L in lists],
                    "n_candidate": int(cand.nunique()), "corroborated": corr,
                    "n_unexplained": len(un_mz), "rescue": rescue,
                    # the chance level of the near-0-ppm matches, measured on this run
                    "null_near": reflist_chance(un_mz, lists, adducts)}
        except Exception:
            pass

    # signal-weighted composition + ammonium/amine degeneracy (composition page)
    nsig = ctx.get("neutral_signal", {})
    ctx["sig_comp_frac"], ctx["sig_comp_abs"] = CMP.signal_by_backbone(merged, nsig)
    # what the pages print: the Assigned readings only, carbon-free ions apart
    ctx["assigned_comp"] = CMP.assigned_composition(merged, ctx.get("reading_signal", {}))
    ctx["shadow"] = CMP.amine_shadow_stats(merged)
    ctx["comp_asg"], ctx["comp_collapsed"], ctx["n_collapsed"] = CMP.collapsed_composition(merged)
    ctx["top_species"] = CMP.top_species_by_signal(merged, nsig, n=8, inorganic=False)
    ctx["top_inorganic"] = CMP.top_species_by_signal(merged, nsig, n=6, inorganic=True)
    ctx["oligomers"] = CMP.oligomer_flag(merged)                 # Assigned neutrals only
    ctx["n_oligomers_candidate_only"] = len(CMP.oligomer_flag(merged, tiers=None)) - len(ctx["oligomers"])
    # polarity (gates positive-only messaging: the amine re-read, the shadow note)
    # + chemical-plausibility QC of the assignments
    ctx["positive"] = any(str(k).rstrip().endswith("+") for k in ctx.get("adduct_counts", {}))
    from peaky.assignment import plausibility as PL
    pol = "+" if ctx["positive"] else "-"
    # the run's context profile (its run-level switches: the NOx-skeleton reading
    # the per-file demotes used), from batch_summary.json; None = the gates as is
    run_prof = _run_context_profile(out_dir)
    ctx["flagged"] = PL.scan(merged, polarity=pol, profile=run_prof)
    # enrich each flagged neutral with its evidence (ppm / isotopes / margin / sane
    # alternative) so the scrutiny page shows WHY it is suspect and whether a saner
    # formula was available — answering "how did we arrive at these?" on the page.
    ev_src = ctx.pop("_flag_ev_src", None)
    if ev_src is not None and ctx["flagged"]:
        ev = _flag_evidence(ev_src, pol, run_prof)
        for d in ctx["flagged"]:
            d.update(ev.get(d["neutral_formula"], {}))
    # single source of truth for "formula disagreements": the merged ledger's own
    # formula_agree column (the artifact the report publishes), with a denominator
    # — not the separate jitter pass, which clusters differently and prints a
    # slightly different number (the 65-vs-68 mismatch).
    if "formula_agree" in merged.columns:
        ctx["n_disagree"] = int((~merged["formula_agree"].astype(bool)).sum())
    if "n_files" in merged.columns:
        ctx["n_multifile"] = int((merged["n_files"] >= 2).sum())

    # whole-spectrum coverage (TS bins explained vs unexplained, count + signal)
    if ts_path and os.path.exists(os.path.expanduser(ts_path)):
        from peaky.batch import timeseries as TS
        # the five columns read below, not the whole series (a large batch's series is millions of rows)
        import pyarrow.parquet as _pq
        _have = set(_pq.read_schema(os.path.expanduser(ts_path)).names)
        ts = pd.read_parquet(os.path.expanduser(ts_path), columns=[
            c for c in ("sample_batch_name", "sample_item_id", "datetime_utc", "mz", "height") if c in _have])
        if not ctx.get("batch_name") and "sample_batch_name" in ts.columns:
            names = ts["sample_batch_name"].dropna().unique()
            if len(names):
                ctx["batch_name"] = str(names[0])
        mat, bin_mz = TS.build_matrix(ts)
        binsig = mat.sum(axis=0)
        # batch-wide MAX intensity per assigned channel: the brightest this ion gets
        # in ANY sample of the FULL batch (the appendix's `max cps`). The per-file
        # value computed above only saw the cover-selected samples; override it
        # with the whole-batch max by matching each channel's ion m/z to its TS bin.
        _bmax = mat.max(axis=0)
        _bins = list(mat.columns)
        _bmz = np.array([float(bin_mz[b]) for b in _bins], dtype=float)
        _bmx = _bmax.reindex(_bins).to_numpy(dtype=float)
        _o = np.argsort(_bmz); _bmz = _bmz[_o]; _bmx = _bmx[_o]

        def _batch_max(mz, tol=8.0):
            i = int(np.searchsorted(_bmz, mz)); best = None
            for j in (i - 1, i):
                if 0 <= j < len(_bmz):
                    ppm = abs(_bmz[j] - mz) / mz * 1e6
                    if ppm <= tol and (best is None or ppm < best[1]):
                        best = (float(_bmx[j]), ppm)
            return None if best is None else best[0]
        if "neutral_formula" in merged.columns and "adduct" in merged.columns:
            mbc = {}
            for _mz, _nf, _ad in zip(merged["mz"], merged["neutral_formula"].astype(str),
                                     merged["adduct"].astype(str)):
                v = _batch_max(float(_mz))
                if v is not None:
                    mbc[(_nf, _ad)] = v
            if mbc:
                ctx["max_h_by_channel"] = mbc     # batch-wide, replaces the rep-file max
                ctx["max_h_scope"] = "batch"
        expl = ctx.get("expl_mz", np.array([]))

        def matched(mz, tol=8.0):
            i = np.searchsorted(expl, mz)
            return any(0 <= j < len(expl) and abs(expl[j] - mz) / mz * 1e6 <= tol
                       for j in (i - 1, i))
        ex = np.array([matched(float(bin_mz[b])) for b in mat.columns])
        ctx["ts"] = {"nbins": int(len(ex)), "expl_count": int(ex.sum()),
                     "expl_signal": float(binsig.values[ex].sum()),
                     "tot_signal": float(binsig.sum())}
        # event overview: per-sample total signal vs wall-clock over the FULL batch
        # (the reader needs to SEE the burst; the cluster pages only show a
        # normalised 0-1 'hour' axis). Mark where the selected files sit.
        try:
            tt = pd.to_datetime(ts["datetime_utc"], utc=True)
            tstamp = tt.groupby(ts["sample_item_id"]).first()
            order = tstamp.sort_values().index
            t0 = tstamp.min()
            hrs = (tstamp.reindex(order) - t0).dt.total_seconds().to_numpy() / 3600.0
            tot = mat.reindex(order).sum(axis=1).to_numpy()
            rep_h = [float((tstamp[r] - t0).total_seconds() / 3600.0)
                     for r in ctx.get("rep_ids", []) if r in tstamp.index]
            ctx["event"] = {"hours": hrs, "total": tot, "rep_hours": rep_h}
        except Exception:
            pass

    for key, fn in [("jitter", "jitter_summary.json"), ("batch", "batch_summary.json"),
                    ("clusters", "clusters_summary.json")]:
        p = f"{out_dir}/{fn}"
        if os.path.exists(p):
            ctx[key] = json.load(open(p))
    vk = f"{FIG}/van_krevelen_full_{tag}.png"
    if os.path.exists(vk):
        ctx["fig"]["vk"] = vk           # single (scatter)
    # cluster figures are PAGED (clusters_<set>_<tag>_p<i>.png) — collect ALL pages
    for key, stem in [("changing", f"clusters_changing_{tag}"),
                      ("changers", f"clusters_changers_{tag}"),
                      ("flat", f"clusters_flat_{tag}"),
                      ("unassigned", f"clusters_unassigned_{tag}")]:
        paged = sorted(glob.glob(f"{FIG}/{stem}_p*.png"),
                       key=lambda s: int(s.rsplit("_p", 1)[1].split(".")[0]))
        if paged:
            ctx["fig"][key] = paged
        elif os.path.exists(f"{FIG}/{stem}.png"):
            ctx["fig"][key] = [f"{FIG}/{stem}.png"]
    cc = f"{TAB}/clusters_changing_{tag}.csv"
    if os.path.exists(cc):
        ctx["changing_csv"] = pd.read_csv(cc)
    # a run the evidence scale assessed nothing on because no file calibrated: the
    # batch summary's reason, else read off the merged rows (a run made before the key)
    na = (ctx.get("batch") or {}).get("levels_not_assessed_reason")
    if not na and {"evidence", "evidence_level"} <= set(merged.columns):
        from peaky.assignment import evidence as _EV
        na = _EV.levels_not_assessed_reason(merged["evidence"], merged["evidence_level"])
    ctx["levels_not_assessed"] = na or None
    ctx.update(_mass_only_context(ctx))
    return ctx


#: the marker the species tables put on a TOF mass-only reading (assignment/mass_only.py)
MASS_ONLY_MARK = "\u2020"


def _mass_only_context(ctx) -> dict:
    """The TOF mass-only flag as the pages read it, off the merged ledger (the
    single source): `mass_only` = the counts split at the run's threshold
    (batch_summary['tof_flag'], else the package default), `mass_only_pairs` =
    the flagged Assigned readings, `mass_only_neutrals` = the neutrals every
    Assigned reading of which is flagged. {} on a run without flag values (not a
    TOF, or made before the flag)."""
    from peaky.assignment import mass_only as MO
    merged = ctx.get("merged")
    thr = ((ctx.get("batch") or {}).get("tof_flag") or {}).get("threshold_mz") or MO.DEFAULT_TOF_FLAG_MZ
    try:
        mo = MO.counts(merged, thr)
    except ValueError:
        mo = None
    if mo is None:
        return {}
    asg = merged["tier"].astype(str).eq("Assigned")
    fl = MO.flagged(merged) & asg
    nf, ad = merged["neutral_formula"].astype(str), merged["adduct"].astype(str)
    every = fl[asg].groupby(nf[asg]).all()
    return {"mass_only": mo, "mass_only_pairs": set(zip(nf[fl], ad[fl])),
            "mass_only_neutrals": set(every[every].index)}


def _mass_only_sentence(ctx) -> str | None:
    """The Findings sentence on the TOF mass-only flag, None without one."""
    mo = ctx.get("mass_only")
    if not mo or not mo.get("n_assigned"):
        return None
    b, a, thr = mo["below"], mo["at_or_above"], mo["threshold_mz"]
    return (f"Mass-only readings (TOF): {mo['n_flagged']} of {mo['n_assigned']} Assigned readings have no "
            f"attached isotope line that speaks for the neutral in any file that assigned them \u2014 "
            f"{b['flagged']} of {b['assigned']} below m/z {thr:g}, where the reading rests on mass alone, and "
            f"{a['flagged']} of {a['assigned']} at or above it, where a TOF's formula space is saturated (a "
            f"shifted-mass decoy is Assigned as often as the real spectrum on two TOFs); they keep their tier "
            f"and are marked {MASS_ONLY_MARK} in the species tables. At or above m/z {thr:g} an unmarked "
            f"reading is not supported either: an isotope line there is weak evidence.")


# ---------------------------------------------------------------------------
# page helpers
# ---------------------------------------------------------------------------
def _close(pdf, fig):
    import matplotlib.pyplot as plt
    pdf.savefig(fig)
    plt.close(fig)


def _text_lines(fig, lines, *, x=0.08, y0=0.90, dy=0.026, size=10, bottom=0.045):
    """Render (style, text) lines top-down. style: 'h' head / 'b' body / 'm' mono /
    'dim' caption / 'gap'.

    Long 'h'/'b'/'dim' lines WRAP to the printable page width so a sentence never
    runs off the right margin (a leading '• '/indent is kept aligned); 'm' lines are
    pre-aligned tables and are left verbatim. If the wrapped block would run past
    `bottom`, the line spacing — and, only if that is not enough, the font size — is
    scaled down so the block still fits the page (a long caption no longer overflows
    the bottom margin)."""
    usable_in = max(1.0, (1.0 - x - 0.07) * A4[0])      # printable width (right margin ~0.07)
    def _budget(fontsize):                              # ~chars that fit at this size
        return max(24, int(usable_in / (0.54 * fontsize / 72.0)))
    def _fs(style):                                     # font size per style
        return (size + 3 if style == "h" else size - 1 if style == "dim"
                else size - 0.5 if style == "m" else size)

    # Pass 1 — expand to physical pieces, honouring wrapping: ('gap', units) | (style, text)
    pieces = []
    for style, txt in lines:
        if style == "gap":
            pieces.append(("gap", (txt or 1)))
            continue
        fs = _fs(style)
        if style in ("h", "b", "dim") and txt and len(str(txt)) > _budget(fs):
            t = str(txt)
            lead = t[:len(t) - len(t.lstrip())]                  # existing indent
            cont = "  " if t.lstrip().startswith("•") else lead  # align under a bullet
            for seg in (textwrap.wrap(t, width=_budget(fs), initial_indent=lead,
                                      subsequent_indent=cont) or [t]):
                pieces.append((style, seg))
        else:
            pieces.append((style, txt))

    # Pass 2 — fit vertically: scale spacing (then font, only if forced) to stay above `bottom`
    n_lines = sum(1 for k, _ in pieces if k != "gap")
    gap_units = sum(v for k, v in pieces if k == "gap")
    extent = (n_lines + gap_units) * dy
    avail = y0 - bottom
    sdy, fscale = dy, 1.0
    if extent > avail > 0:
        sdy = dy * avail / extent
        line_h = 1.16 * size / 72.0 / A4[1]             # ~line height (figure fraction)
        if sdy < line_h:                                # spacing alone not enough -> shrink font
            fscale = sdy / line_h

    y = y0
    for kind, val in pieces:
        if kind == "gap":
            y -= sdy * val
            continue
        kw = dict(fontsize=_fs(kind) * fscale, color=INK, va="top", family="sans-serif")
        if kind == "h":
            kw.update(weight="bold")
        elif kind == "m":
            kw.update(family="monospace")
        elif kind == "dim":
            kw.update(color=GREY)
        fig.text(x, y, val, **kw)
        y -= sdy
    return y


def _image_page(pdf, png, title, *, landscape=False, dpi=200, native=False, src_dpi=170):
    """Embed a PNG as one page. native=True makes the PAGE the image's own size
    (page = pixels/src_dpi inches) so a tall cluster figure embeds 1:1 and stays
    fully legible (the page is tall; scroll). Otherwise fit to A4 (landscape opt)."""
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    img = mpimg.imread(png)
    if native:
        ih, iw = img.shape[0] / src_dpi, img.shape[1] / src_dpi
        Th = 0.5 if title else 0.0                  # title strip (inches); the figures
        fig = plt.figure(figsize=(iw, ih + Th), dpi=src_dpi)   # carry their own title
        if title:
            fig.text(0.01, 1 - 0.20 / (ih + Th), title, fontsize=12, weight="bold",
                     color=INK, va="top")
        ax = fig.add_axes([0.005, 0.002, 0.99, ih / (ih + Th)])
        ax.imshow(img); ax.axis("off")
        pdf.savefig(fig); plt.close(fig)
        return
    figsize = (A4[1], A4[0]) if landscape else A4
    fig = plt.figure(figsize=figsize, dpi=dpi)
    if title:
        fig.text(0.04, 0.975, title, fontsize=13, weight="bold", color=INK)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.93] if title else [0.02, 0.02, 0.96, 0.96])
    ax.imshow(img); ax.axis("off")
    pdf.savefig(fig, dpi=dpi)
    plt.close(fig)


def _pct(part, whole):
    return 100.0 * part / whole if whole else 0.0


def _num(v, fmt: str, missing: str = "?") -> str:
    """A recorded number in `fmt` (a long float never prints raw); `missing` when
    it is absent or not a number."""
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return missing


def _amine_r_min(ctx) -> tuple[float, bool]:
    """(the amine co-variation r minimum of the run, whether the run recorded it):
    batch_summary's `amine_r_min` (or its evidence-level block's), else the
    batch's code default, read off assign_batch.run so the two cannot part."""
    b = ctx.get("batch") or {}
    for v in (b.get("amine_r_min"), (b.get("evidence_levels") or {}).get("amine_r_min")):
        try:
            return float(v), True
        except (TypeError, ValueError):
            continue
    import inspect

    from peaky.batch import assign_batch as AB
    return float(inspect.signature(AB.run).parameters["amine_r_min"].default), False


def _amine_r_text(ctx) -> str:
    """'r>=0.6' with the source of the number when the run did not record it."""
    r, recorded = _amine_r_min(ctx)
    return f"r>={r:g}" if recorded else f"r>={r:g}, the code default; the run did not record it"


def _scorer_text(ctx) -> str:
    """How the run scored its candidates, from batch_summary's `scorer`."""
    sc = (ctx.get("batch") or {}).get("scorer")
    if sc == "local":
        return "isotope-pattern scoring of every candidate in-process (the local scorer)"
    if sc == "server":
        return "isotope-pattern scoring by the server (match_compounds)"
    return ("isotope-pattern scoring of every candidate (in-process by default, the server's "
            "match_compounds with PEAKY_LOCAL_SCORING=0; this run did not record which)")


def _share1(frac: float) -> str:
    """A fraction as a percent to one decimal; a non-zero one under 0.05 % is '<0.1%'."""
    v = 100.0 * float(frac)
    return "<0.1%" if 0.0 < v < 0.05 else f"{v:.1f}%"


def _share(frac: float) -> str:
    """A fraction as a whole percent that never rounds a non-zero share to 0% or a
    partial one to 100% ('<1%', '>99%')."""
    v = 100.0 * float(frac)
    if 0.0 < v < 0.5:
        return "<1%"
    if 99.5 <= v < 100.0:
        return ">99%"
    return f"{v:.0f}%"


# readable descriptor for each ion channel (so the breakdown names the actual adduct)
_ADDUCT_DESC = {
    "[M+H]+": "protonated", "[M-H]-": "deprotonated",
    "[M+Br]-": "Br- cluster", "[M+HBr+Br]-": "di-bromide cluster", "[M+Br2]-": "Br2 cluster",
    "[M+CO3]-": "CO3- cluster", "[M+HBr+CO3]-": "HBr.CO3- cluster", "[M+HSO4]-": "HSO4- cluster",
    "[M+(CH4N2O)H]+": "urea cluster", "[M+Na]+": "Na+ adduct", "[M+NH4]+": "NH4+ adduct",
    "[M+Cl]-": "Cl- cluster", "[M+I]-": "I- cluster",
    "[M+NO3]-": "NO3- cluster", "[M+^NO3]-": "[15N]O3- cluster",
    "[M+^NH4]+": "[15N]H4+ adduct", "[M+^NH4-H2O]+": "[15N]H4+ adduct, dehydrated",
    "[M+H-H2O]+": "protonated, dehydrated",
}


def _adduct_label(a) -> str:
    a = str(a)
    d = _ADDUCT_DESC.get(a)
    return f"{a}  ({d})" if d else a


_ISO_C13 = 1.0033548   # 13C - 12C; used to recover isotopologue mass error


def _run_context_profile(out_dir: str):
    """The run's ContextProfile from its batch_summary.json (`context` +
    `context_flags`); None when the summary or its context is missing."""
    try:
        with open(os.path.join(out_dir, "batch_summary.json")) as fh:
            bs = json.load(fh)
        if not bs.get("context"):
            return None
        from peaky.chem import contexts as X
        return X.as_profile(bs["context"], bs.get("context_flags"))
    except Exception:  # noqa: BLE001 -- an older or partial run dir: the gates as is
        return None


def _flag_evidence(a, polarity, profile=None):
    """Per-neutral evidence for the scrutiny page: smallest |ppm|, count of CONFIRMED
    isotopologues (0 = no corroboration), eff_margin to the runner-up, and whether a
    chemically PLAUSIBLE alternative existed within the candidate set (parsed from the
    `alternatives` JSON) — i.e. whether the implausible fit was forced or passed over a
    saner one. Returns {neutral_formula: {ppm, iso, margin, sane_alt}}."""
    from peaky.assignment import plausibility as PL
    out = {}
    if "neutral_formula" not in a.columns:
        return out
    m0 = a[a["role"] == "M0"]
    for nf, sub in m0.groupby(m0["neutral_formula"].astype(str)):
        r = sub.iloc[(sub["ppm_error"].abs().argmin()
                      if "ppm_error" in sub.columns and sub["ppm_error"].notna().any() else 0)]
        iso = 0
        raw = r.get("isotopologues")
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                iso = len(json.loads(raw))
            except Exception:
                iso = 0
        sane = None
        alt = r.get("alternatives")
        if isinstance(alt, str) and alt.strip().startswith("["):
            try:
                for d in json.loads(alt):
                    af = d.get("formula")
                    if af and PL.implausible(af, tier="Candidate", polarity=polarity,
                                             profile=profile) is None:
                        sane = f"{af} @ {d.get('ppm'):+.2f} ppm" if d.get("ppm") is not None else af
                        break
            except Exception:
                pass
        out[nf] = {"ppm": float(r["ppm_error"]) if pd.notna(r.get("ppm_error")) else None,
                   "iso": int(iso),
                   "margin": float(r["eff_margin"]) if pd.notna(r.get("eff_margin")) else None,
                   "sane_alt": sane}
    return out


_CLAIM_COLOUR = _SC.CLAIM_COLOUR
#: best first: the four claims, then the reagent and not-assessed buckets
_CLAIM_RANK = {"identified": 0, "neutral": 1, "ion": 2, "tentative": 3, "reagent": 4, "not assessed": 5}
#: the evidence-level bars (docs/EVIDENCE_LEVELS.md), in the claim colours; any
#: other letter (a run levelled before the scale) is grey, never a KeyError
_LEVEL_COLOUR = _SC.LEVEL_COLOUR


def _claim_keys(*tallies) -> list:
    """The claim keys a page shows: the four claims always, a bucket (reagent,
    not assessed) only when one of the `tallies` counts it."""
    from peaky.assignment import evidence as EV
    extra = [b for b in (EV.CLAIM_REAGENT, EV.CLAIM_NA)
             if any((t or {}).get(b, 0) for t in tallies)]
    return [*EV.CLAIMS, *extra]


def _only_not_assessed(cc: dict | None) -> bool:
    """Every claim-bearing row of the run is NA (a TOF-class or class-less run)."""
    from peaky.assignment import evidence as EV
    return bool(cc) and cc.get(EV.CLAIM_NA, 0) > 0 and not any(cc.get(c, 0) for c in EV.CLAIMS)


def _claim_row(merged) -> pd.Series:
    """The tier x claim crosstab row of each merged row: its tier, or `ion-only`
    for an ion-only row (`ion_only_of` set), which is kept out of its tier's row."""
    row = (merged["tier"].astype(object).where(merged["tier"].notna(), "")
           if "tier" in merged.columns else pd.Series("", index=merged.index, dtype=object))
    if "ion_only_of" in merged.columns:
        row = row.where(merged["ion_only_of"].isna(), "ion-only")
    return row


def _claim_rows(row: pd.Series) -> list:
    """Crosstab rows in print order: Assigned, Candidate, any other tier, ion-only."""
    seen = set(row.astype(str))
    rest = sorted(seen - {"Assigned", "Candidate", "ion-only", ""})
    return ["Assigned", "Candidate", *rest] + (["ion-only"] if "ion-only" in seen else [])


def _claim_signal(a, merged, claim_of_pair) -> dict:
    """The committed signal by claim. Every per-file M0 height is credited with the
    MERGED claim (and crosstab row) of its (neutral, adduct); a reading no merged
    row carries is its own `unmatched` bucket, never folded into tentative. The
    denominator is ALL per-file M0 height. {} when there is none."""
    from peaky.assignment import evidence as EV
    m0 = a[a["role"].astype(str) == "M0"]
    tot = float(m0["h"].sum()) if len(m0) else 0.0
    if tot <= 0:
        return {}
    key = list(zip(m0["neutral_formula"].astype(str), m0["adduct"].astype(str)))
    cl = pd.Series([claim_of_pair.get(k, "unmatched") for k in key], index=m0.index)
    mrow = _claim_row(merged)
    row_of = dict(zip(zip(merged["neutral_formula"].astype(str), merged["adduct"].astype(str)), mrow))
    rw = pd.Series([row_of.get(k, "") for k in key], index=m0.index)
    h = m0["h"]
    by_tier = {r: {c: float(h[(rw == r) & (cl == c)].sum()) / tot for c in EV.CLAIM_KEYS}
               for r in _claim_rows(mrow)}
    return {
        "claim_signal": {c: float(h[cl == c].sum()) / tot for c in (*EV.CLAIM_KEYS, "unmatched")},
        # the crosstab's Assigned row: ion-only rows stay in their own row
        "claim_signal_assigned": by_tier["Assigned"],
        "claim_signal_by_tier": by_tier,
    }


def _best_claims(claim_of_pair: dict) -> dict:
    """{neutral: its best claim over its channels} (identified > neutral > ion >
    tentative > reagent > not assessed)."""
    best: dict = {}
    for (nf, _ad), c in claim_of_pair.items():
        if nf not in best or _CLAIM_RANK.get(c, 9) < _CLAIM_RANK.get(best[nf], 9):
            best[nf] = c
    return best


def _cps(h):                                  # compact cps: 3.3M / 120k / 840
    if h is None or not (h == h) or h <= 0:
        return "  -"
    if h >= 9.95e5:
        return f"{h / 1e6:.1f}M"
    if h >= 995:
        return f"{h / 1e3:.0f}k"
    return f"{h:.0f}"


def _iso_ppm(per_file_frames):
    """Isotopologue mass error (ppm): per file, match each M0's predicted 13C M+1
    (parent ion m/z + 1.00335) to the nearest iso_child peak. iso_child rows carry
    no ppm_error of their own, so recompute it here."""
    import numpy as np
    out = []
    for d in per_file_frames:
        if "role" not in d.columns or "mz" not in d.columns:
            continue
        iso = np.sort(d[d["role"] == "iso_child"]["mz"].dropna().to_numpy())
        if not len(iso):
            continue
        for mz in d[d["role"] == "M0"]["mz"].dropna():
            tgt = float(mz) + _ISO_C13
            j = np.searchsorted(iso, tgt)
            for k in (j - 1, j):
                if 0 <= k < len(iso):
                    p = (iso[k] - tgt) / tgt * 1e6
                    if abs(p) <= 6:
                        out.append(p); break
    return out


# ---------------------------------------------------------------------------
# sections  (each draws page(s); add/reorder freely)
# ---------------------------------------------------------------------------
def cover(ctx, pdf):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)
    batch = ctx.get("batch_name") or ctx["label"]
    fig.text(0.08, 0.93, "Peak Assignment Report", fontsize=20, weight="bold", color=INK)
    fig.text(0.08, 0.895, batch, fontsize=14, color=INK)
    _bsel = (ctx.get("batch") or {}).get("selection") or {}
    _pipe = ("single-sample" if ctx.get("n_files", 1) <= 1
             else _bsel.get("method") or "batch")   # the recorded selector, never a hard-coded rule
    fig.text(0.08, 0.872, f"{ctx['label']} · {_pipe} pipeline", fontsize=11, color=GREY)
    meta = ctx.get("version", "")
    if ctx.get("generated"):
        meta = f"{meta}  ·  generated {ctx['generated']}" if meta else f"generated {ctx['generated']}"
    if meta:
        fig.text(0.08, 0.852, meta, fontsize=8.5, color=GREY)
    if ctx.get("run_id"):
        fig.text(0.08, 0.834, f"Report ID:  {ctx['run_id']}", fontsize=8.5, color=GREY)

    tiers = ctx["tiers"]; idn = tiers.get("Assigned", 0); cn = tiers.get("Candidate", 0)
    ts = ctx.get("ts"); sig = (_pct(ts["expl_signal"], ts["tot_signal"]) if ts else None)
    ex_c = (_pct(ts["expl_count"], ts["nbins"]) if ts else None)
    head = [("h", "Summary"), ("gap", 0.3)]
    _info = ctx.get("levels_info") or {}
    if ctx.get("claims") and _only_not_assessed(ctx["claims"]):
        # a TOF-class (or class-less) run: the scale does not assess it
        from peaky.reporting.report import na_detail
        head += [("b", f"Claims: not assessed on this instrument class   (of {ctx['n_m0']} merged rows)"),
                 ("dim", f"   {na_detail(_info)}: the evidence scale needs an Orbitrap-class width model; "
                         "the tier below is the run's verdict")]
    elif ctx.get("claims"):                 # the claim leads; the tier and level lines follow
        _c = ctx["claims"]; _s = ctx.get("claim_signal")
        _keys = _claim_keys(_c)
        head.append(("b", "Claims: " + " · ".join(f"{_c[k]} {k}" for k in _keys)
                          + f"   (of {ctx['n_m0']} merged rows)"))
        if _s:
            head.append(("dim", f"   identified carries {100 * _s['identified']:.0f}% of the "
                                "committed-peak signal, "
                                + ", ".join(f"{k} {100 * _s.get(k, 0.0):.0f}%" for k in _keys[1:])
                                + " -- see the Claims page"))
            if _s.get("unmatched", 0) >= 0.005:
                head.append(("dim", f"   the other {100 * _s['unmatched']:.0f}% is per-file signal "
                                    "with no merged row"))
        else:
            head.append(("dim", "   read from the evidence level; the tier below is a separate "
                                "verdict -- see the Claims page"))
        if ctx.get("levels_not_assessed"):
            head.append(("dim", f"   {ctx['levels_not_assessed']}"))
    head += [
        ("b", f"Unique analytes assigned (M0):   {ctx['n_m0']}   "
              f"({idn} Assigned / {cn} Candidate)"),
        ("b", f"Distinct neutral compounds:       {ctx['n_neutrals']}"),
    ]
    if ctx.get("evidence_levels"):
        from peaky.reporting.report import SCALE_NAME, scale_note
        _ev = ctx["evidence_levels"]
        head += [("b", "Evidence levels (2c best .. 5b):  "
                       + " · ".join(f"{k} {v}" for k, v in _ev.items())),
                 ("dim", f"   on {sum(_ev.values())} of {ctx['n_m0']} merged rows -- {SCALE_NAME}; "
                         "see the Evidence levels page")]
    if ctx.get("levels_info"):
        from peaky.reporting.report import scale_note
        if scale_note(_info):        # an older-scale run has no level of this scale: said even then
            head.append(("dim", f"   this run was {scale_note(_info)}"))
    rc = ctx.get("role_count", {})
    if rc:
        tot = sum(rc.values())
        asg = rc.get("M0", 0) + rc.get("iso_child", 0) + rc.get("reagent", 0)
        scope = "" if ctx.get("n_files", 1) <= 1 else f" (pooled over {ctx['n_files']} files)"
        head += [
            ("b", f"Peaks{scope}:".ljust(34) + f"{tot} total"),
            ("dim", f"   {asg} assigned ({rc.get('M0', 0)} M0 + {rc.get('iso_child', 0)} isotopologues "
                    f"+ {rc.get('reagent', 0)} reagent + {rc.get('artifact', 0)} artifact) · "
                    f"{rc.get('unexplained', 0)} unexplained ({_pct(rc.get('unexplained', 0), tot):.0f}%)")]
    if ts:
        head += [
            ("b", f"Spectral coverage:                {ex_c:.0f}% of m/z bins, "
                  f"{sig:.0f}% of signal explained"),
            ("b", f"Unexplained:                      {ts['nbins']-ts['expl_count']} bins "
                  f"({100-ex_c:.0f}% count, {100-sig:.0f}% signal)"),
        ]
        rf = ctx.get("role_signal_frac", {})
        if rf.get("reagent", 0) >= 0.05:        # reagent-dominated (e.g. Br-): be honest
            head += [("dim", "   of detected signal:  analyte (M0+iso) "
                             f"{rf['analyte']*100:.0f}%,  reagent ion {rf['reagent']*100:.0f}%,  "
                             f"unexplained {rf['unexplained']*100:.0f}%")]
    nf = ctx.get("n_files", 1)
    bsel = (ctx.get("batch") or {}).get("selection") or {}
    # "15 files (10 cover + 5 residual)" once the residual stage has added files
    _res_k = int((bsel.get("residual") or {}).get("k") or 0)
    _by_stage = (ctx.get("batch") or {}).get("n_files_by_stage") or {}
    _n_res = int(_by_stage.get("residual", _res_k)) if _res_k else 0
    _n_ep = int(_by_stage.get("episode") or 0)
    _parts = [f"{nf - _n_res - _n_ep} cover"] + ([f"{_n_ep} episode"] if _n_ep else []) \
        + ([f"{_n_res} residual"] if _n_res else [])
    files_txt = f"{nf} files ({' + '.join(_parts)})" if len(_parts) > 1 else f"{nf} files"
    if nf <= 1:
        sel_txt = "Single sample assigned (no merge)."
    elif bsel.get("method") == "presence-cover":
        sel_txt = (f"{files_txt}: presence set-cover selection — greedy over the "
                   f"{bsel.get('n_bins', '?')} m/z bins present in ≥{bsel.get('min_prevalence', 2)} "
                   f"samples (no height floor); {bsel.get('achieved_coverage', 0):.0%} of "
                   f"them covered, stopped on {bsel.get('stop_reason', '?')}"
                   + (f" (budget k_max={bsel.get('k_max')} hit while still gaining — "
                      "coverage is incomplete)" if bsel.get("stop_reason") == "k_max" else "")
                   + "; merged by m/z." + _residual_cover_text(bsel))
    else:                                   # a run folder without a selection record
        sel_txt = (f"{nf} files assigned and merged by m/z (this run's batch_summary.json "
                   "carries no selection record).")
    head += [("gap", 1), ("h", "Samples assigned"), ("gap", 0.3), ("b", sel_txt)]
    head += _sample_preview(ctx.get("samples", []))
    # persistence path of the admission gate: state the RESOLVED threshold (the
    # fraction the run actually compared against) and the knob it came from --
    # `occurrence_min` is the knob ('auto' by default) and cannot be formatted
    # as a percentage; `occurrence_threshold` is None when the path was off.
    _adm = (ctx.get("batch") or {}).get("admission") or {}
    _thr = _adm.get("occurrence_threshold")
    _n_occ_files = ctx.get("n_admitted_occurrence_files")
    if (ctx.get("n_admitted_occurrence") or _n_occ_files) and _thr is not None:
        # per-file rows are the path's real activity; the merged count is what
        # survived the merge's tier-then-score consensus (see load_context)
        _pf = (f"{_n_occ_files} per-file peak rows, " if _n_occ_files is not None else "")
        head.append(("dim", f"   {_pf}{ctx.get('n_admitted_occurrence', 0)} of {ctx.get('n_m0', '?')} "
                            f"merged peaks were eligible by persistence only: a peak within "
                            f"tolerance in ≥{float(_thr):.0%} of spectra (occurrence-min "
                            f"{_adm.get('occurrence_min', 'auto')}), below the height gate"))
    _gate = (ctx.get("batch") or {}).get("gate") or {}
    if _gate.get("x_edge") is not None:
        head.append(("dim", f"   brightness floor derived from the batch: {_gate['x_edge']:g}x the "
                            f"noise edge ({_gate.get('share_at_x', 0):.0%} of the admitted peaks "
                            f"transient, ≤{_gate.get('max_transient_share', 0):.0%} allowed; "
                            f"{(_gate.get('share_at_1') or 0):.0%} at 1x)"))
    _tr = (ctx.get("batch") or {}).get("traces") or {}
    if _tr.get("n_rows"):
        head.append(("dim", f"   traces: {_tr.get('n_recentred', 0)} of {_tr['n_rows']} ledger anchors "
                            f"re-centred on their own trace (median move "
                            f"{_num(_tr.get('median_abs_move_ppm', 0), '.3g')} ppm), {_tr.get('n_collapsed', 0)} "
                            f"competing labels collapsed onto {_tr.get('n_traces', '?')} traces; "
                            f"stamping window ±{_num(_tr.get('stamp_tol_ppm'), '.2f')} ppm "
                            f"(per-ion scatter {_num(_tr.get('sigma_ppm'), '.3g', 'n/a')} ppm)"))
    j = ctx.get("jitter", {})
    if j:
        nm = ctx.get("n_multifile")
        nd = ctx.get("n_disagree", j.get("formula_disagreements", "?"))
        tu = j.get("tier_unstable", "?")
        dis = (f"{nd} of {nm} multi-file ({_pct(nd, nm):.0f}%)"
               if nm and isinstance(nd, int) else f"{nd}")
        tus = (f"{tu} of {nm} multi-file ({_pct(tu, nm):.0f}%)"
               if nm and isinstance(tu, int) else f"{tu}")
        head += [
            ("gap", 1),
            ("h", "File-to-file reproducibility"),
            ("gap", 0.3),
            ("b", f"Per-file calibration spread:  {j.get('offset_spread_ppm','?')} ppm"),
            ("b", f"Mass jitter (median / p95):   {j.get('mz_jitter_raw_median','?')} / "
                  f"{j.get('mz_jitter_raw_p95','?')} ppm  (≈ genuine peak noise)"),
            ("b", f"Formula disagreements:        {dis}  (same m/z, different formula)"),
            ("b", f"Tier-unstable assignments:    {tus}  (flip Assigned <-> Candidate)"),
            ("dim", "On a disagreement/flip the merge keeps the highest tier, then the "
                    "highest match score."),
        ]
    _text_lines(fig, head, y0=0.80, dy=0.029)
    _close(pdf, fig)


#: the end share of a run's samples in which a maximum sits too close to the end
#: of the run to tell a transient from a rise, so it is never called a transient event
EVENT_LATE_FRAC = 0.10


def _event_sentence(hours, total, *, bar: float | None = None,
                    late_frac: float = EVENT_LATE_FRAC) -> str | None:
    """The Findings sentence on the per-sample total signal (`hours`, `total` in
    time order), read against the late-run baseline (the median of the last
    third of the samples). It says 'a transient event' only when the maximum
    reaches the report's own transient bar (`bar`, default cluster.PEAK_RANGE:
    the burst bar a varying trace is held to) and does not sit in the last
    `late_frac` of the samples: a maximum that late is too close to the end of
    the run to tell a transient from a rise, and the sentence says so.
    Below the bar it says there is none and gives the band (5th-95th
    percentile) the samples sit in. None with fewer than 3 finite samples or
    no positive baseline."""
    if bar is None:
        from peaky.batch import cluster as CL
        bar = CL.PEAK_RANGE
    h = np.asarray(hours, float)
    tt = np.asarray(total, float)
    ok = np.isfinite(tt)
    n = int(ok.sum())
    if n < 3:
        return None
    tv, hv = tt[ok], h[ok]
    tail = tv[max(1, int(n * 2 / 3)):]
    base = float(np.median(tail)) if len(tail) else float(np.median(tv))
    if not base > 0:
        return None
    k = int(np.argmax(tv))
    ratio, pk_h = float(tv[k]) / base, float(hv[k])
    late = k >= n - max(1, int(np.ceil(n * late_frac)))
    if ratio >= bar and not late:
        return (f"Total signal peaks at hour {pk_h:.1f} — {ratio:.1f}x the late-run baseline (the median of "
                f"the last third of the samples) — then decays (a transient event).")
    if ratio >= bar:
        return (f"Total signal reaches its maximum at hour {pk_h:.1f}, {ratio:.1f}x the late-run baseline (the "
                f"median of the last third of the samples), in the last {late_frac:.0%} of the samples: too close "
                "to the end of the run to tell a transient event from a rise.")
    lo, hi = np.percentile(tv / base, [5, 95])
    return (f"No transient event: the total signal's maximum (hour {pk_h:.1f}) is {ratio:.2f}x the late-run "
            f"baseline (the median of the last third of the samples), below the report's {bar:.1f}x transient "
            f"bar; 90% of the samples lie within {lo:.2f}-{hi:.2f}x of that baseline.")


#: the bright-CHO clause: the `BRIGHT_CHO_N` brightest CHO neutrals carry at
#: least `BRIGHT_CHO_SHARE` of the Assigned organic signal
BRIGHT_CHO_N = 5
BRIGHT_CHO_SHARE = 0.5
#: what the inorganic class holds, in a reader's words (composition.is_inorganic)
INORGANIC_WHAT = "carbon-free, or one carbon only as a carbon oxide / sulfide or a cyanide / cyanate"


def _has_ammonium_channel(ctx) -> bool:
    """Whether the run reads an NH4+ or a urea adduct: the channels whose [M+NH4]+ /
    amine degeneracy the ammonium/amine re-read acts on."""
    return any(("NH4" in str(k)) or ("CH4N2O" in str(k)) for k in ctx.get("adduct_counts", {}))


def _composition_lines(ctx) -> list:
    """The Findings bullet on what the chemistry is, by signal: the Assigned
    readings only (composition.assigned_composition), the organic classes as
    shares of the organic signal beside the CHON share by count of the same
    Assigned organic neutrals, then the inorganic ions (reagent ions, inorganic
    acids, carbon oxides, pseudo-halides) as a share of all Assigned signal.
    The ammonium/amine note only on a run with an NH4+ or urea channel; the
    bright-CHO clause only when the `BRIGHT_CHO_N` brightest CHO neutrals carry
    `BRIGHT_CHO_SHARE` of the organic signal, and scoped to it."""
    from peaky.batch import composition as CMP
    ac = ctx.get("assigned_comp") or {}
    of = ac.get("organic_frac") or {}
    if not ac.get("n_readings"):
        return [("b", "• No reading is held at tier Assigned, so no composition by signal is given.")]
    out = []
    if of:
        cnt = ac.get("count", {})
        n_org = sum(v for k, v in cnt.items() if k != CMP.INORGANIC)
        parts = " / ".join(f"{_share(of[k])} {k}" for k in CMP.ORGANIC_CLASSES if k in of)
        out.append(("b", f"• By signal, the Assigned organic readings are {parts} — vs "
                         f"{_pct(cnt.get('CHON', 0), n_org):.0f}% CHON by count of the same neutrals"))
        if _has_ammonium_channel(ctx):   # the CHON count inflation is the amine re-read
            out.append(("b", "  (the count is inflated by mass-degenerate ammonium/amine re-reads; "
                             "see Composition)."))
        top = CMP.top_share(ac, "CHO", BRIGHT_CHO_N)
        if top >= BRIGHT_CHO_SHARE:
            k = min(BRIGHT_CHO_N, sum(1 for kl, _v in (ac.get("by_neutral") or {}).values() if kl == "CHO"))
            who = "The brightest CHO neutral carries" if k == 1 else f"The {k} brightest CHO neutrals carry"
            out.append(("b", f"  {who} {_share(top)} of the Assigned organic signal: a few bright CHO species "
                             "carry most of it."))
    if ac.get("inorganic_frac", 0.0) > 0:
        out.append(("b", f"  Reagent and inorganic ions ({INORGANIC_WHAT}) carry {_share(ac['inorganic_frac'])} "
                         "of the Assigned M0 signal; they are kept out of CHO / CHON / CHOS."))
    return out


def findings(ctx, pdf):
    """Plain-language findings page (after the claim summary): the event time-trace
    plus data-driven takeaways — top species by signal, signal-weighted
    composition, and the oligomer/HOM fingerprint. Answers 'what changed during
    the run?' before the QC detail. Everything is derived from the data, so it
    works for any batch."""
    import matplotlib.pyplot as plt
    ev = ctx.get("event"); top = ctx.get("top_species", [])
    scf = ctx.get("sig_comp_frac", {}); olig = ctx.get("oligomers", [])
    if not (ev or top or ctx.get("top_inorganic")):
        return
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.955, "Findings", fontsize=16, weight="bold", color=INK)
    rise_txt = None
    if ev and len(ev.get("total", [])):
        ax = fig.add_axes([0.10, 0.60, 0.82, 0.27])
        h = np.asarray(ev["hours"], float); tt = np.asarray(ev["total"], float)
        ax.plot(h, tt, color="#1D9E75", lw=1.5)
        ax.fill_between(h, tt, color="#1D9E75", alpha=0.12)
        for rh in ev.get("rep_hours", []):
            ax.axvline(rh, color="#888", lw=0.7, ls=":")
        ax.set_xlabel("hour of experiment (UTC)", fontsize=9)
        ax.set_ylabel("total signal (cps)", fontsize=9)
        ax.set_title("Event overview — total signal vs time (dotted = assigned samples)",
                     loc="left", fontsize=10.5)
        ax.grid(alpha=0.3)
        rise_txt = _event_sentence(h, tt)
    lines = []
    if rise_txt:
        lines += [("b", "• " + rise_txt)]
    lines += _composition_lines(ctx) if scf else []
    mo_txt = _mass_only_sentence(ctx)
    if mo_txt:
        lines += [("b", "• " + mo_txt)]
    mo_n = ctx.get("mass_only_neutrals") or set()

    def _mk(f) -> str:                      # the species tables' mass-only marker
        return MASS_ONLY_MARK if str(f) in mo_n else ""
    inorg = ctx.get("top_inorganic", [])
    if top or inorg:
        lines += [("gap", 0.6), ("h", "Top species by signal"), ("gap", 0.25),
                  ("dim", "share = of all per-file M0 height (every tier); reagent and inorganic ions are "
                          "listed apart, below")]
    if top and ctx.get("claim_of_pair"):
        # the neutral's best claim over its channels (identified > neutral > ion > tentative)
        best = _best_claims(ctx["claim_of_pair"])
        lines.append(("m", f"   share   class   {'claim':<12}   neutral"))
        for r in top[:8]:
            lines.append(("m", f"   {r['frac']*100:>4.1f}%   {r['klass']:5s}   "
                               f"{best.get(str(r['neutral_formula']), '-'):<12}   {r['neutral_formula']}"
                               f"{_mk(r['neutral_formula'])}"))
    elif top:
        lines.append(("m", "   share   class   neutral"))
        for r in top[:8]:
            lines.append(("m", f"   {r['frac']*100:>4.1f}%   {r['klass']:5s}   {r['neutral_formula']}"
                               f"{_mk(r['neutral_formula'])}"))
    if top and mo_n and any(str(r["neutral_formula"]) in mo_n for r in top[:8]):
        lines.append(("dim", f"{MASS_ONLY_MARK} = TOF mass-only flag: every Assigned reading of the neutral rests "
                             "on mass alone (tier unchanged)"))
    if inorg:
        items = [f"{r['neutral_formula']} {_share1(r['frac'])}" for r in inorg[:6]]
        lines.append(("m", "   reagent and inorganic ions (C-free or inorganic C):"))
        for k in range(0, len(items), 3):             # 3 per line (a mono line never wraps)
            lines.append(("m", "      " + ", ".join(items[k:k + 3])))
    n_olig_cand = int(ctx.get("n_oligomers_candidate_only") or 0)
    if olig or n_olig_cand:
        nsig = ctx.get("neutral_signal", {})
        n_olig = len(olig)
        olig = sorted(olig, key=lambda f: nsig.get(f, 0.0), reverse=True)[:12]
        lines += [("gap", 0.6), ("h", "Accretion / oligomer products (Assigned, high C & O, by signal)"),
                  ("gap", 0.25)]
        for k in range(0, len(olig), 6):           # wrap ~6 formulas per line (no edge clip)
            lines.append(("m", "   " + ", ".join(f + _mk(f) for f in olig[k:k + 6])))
        if not olig:
            lines.append(("m", "   none at tier Assigned"))
        lines += [("dim", "high-carbon high-oxygen neutrals held at tier Assigned — candidate HOM dimers /"),
                  ("dim", "oligomers, often the most event-specific signal"
                          + (f" ({len(olig)} of {n_olig} shown)." if n_olig > len(olig) else "."))]
        if any(f in mo_n for f in olig):
            lines.append(("dim", f"{MASS_ONLY_MARK} = TOF mass-only flag (no attached isotope line of the neutral's "
                                 "own elements in any Assigned file; tier unchanged)."))
        if n_olig_cand:
            lines.append(("dim", f"{n_olig_cand} more high-C high-O neutral(s) hold no Assigned reading (Candidate "
                                 "or ion-only rows only) and are not listed."))
    _text_lines(fig, lines, y0=0.52, dy=0.027, size=9.5)
    _close(pdf, fig)


def coverage(ctx, pdf):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.965, "Assignment quality", fontsize=15, weight="bold", color=INK)

    # (a) mean match score, Assigned vs Candidate
    sbt = ctx.get("score_by_tier", {})
    tiers = [t for t in ("Assigned", "Candidate") if t in sbt]
    ax = fig.add_axes([0.11, 0.74, 0.33, 0.17])
    ax.bar(tiers, [sbt[t] for t in tiers], color=["#1D9E75", "#E0A93B"][:len(tiers)], width=0.55)
    for i, t in enumerate(tiers):
        ax.text(i, sbt[t], f"{sbt[t]:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mean match score", fontsize=9)
    ax.set_title("Match score by confidence", loc="left", fontsize=11)

    # (b) mass error (ppm) by category: Assigned / Candidate / isotopologues
    pbc = ctx.get("ppm_by_cat", {})
    ax2 = fig.add_axes([0.58, 0.74, 0.34, 0.17])
    cats = [c for c in ("Assigned", "Candidate", "isotopologue") if c in pbc]
    if cats:
        bp = ax2.boxplot([pbc[c] for c in cats], vert=True, showfliers=False, widths=0.5,
                         patch_artist=True, medianprops=dict(color="#111"))
        for patch, c in zip(bp["boxes"], ["#1D9E75", "#E0A93B", "#9AD1BE"]):
            patch.set_facecolor(c)
        ax2.set_xticklabels([f"{c}\n(n={len(pbc[c])})" for c in cats], fontsize=8)
        ax2.axhline(0, color="0.7", lw=0.7)
    ax2.set_ylabel("mass error (ppm)", fontsize=9)
    ax2.set_title("Mass accuracy", loc="left", fontsize=11)

    # (c) signal & peak share by ROLE — analyte (M0+iso) / reagent ion / unexplained.
    # Splitting out the reagent is the honest "explained" picture: a Br- spectrum is
    # mostly the reagent ion, so a single "98% explained" number is misleading.
    rc = ctx.get("role_count", {}); rs = ctx.get("role_signal", {})
    def _roles(d):
        tot = sum(d.values()) or 1.0
        return (100 * (d.get("M0", 0) + d.get("iso_child", 0)) / tot,
                100 * d.get("reagent", 0) / tot,
                100 * (d.get("unexplained", 0) + d.get("artifact", 0)) / tot)
    ax3 = fig.add_axes([0.11, 0.47, 0.33, 0.17])
    if rc or rs:
        for y, d in zip([1, 0], [rc, rs]):
            an, rg, ot = _roles(d)
            ax3.barh(y, an, color="#1D9E75")
            ax3.barh(y, rg, left=an, color="#378ADD")
            ax3.barh(y, ot, left=an + rg, color="#D85A30")
            for v, x in ((an, an / 2), (rg, an + rg / 2), (ot, an + rg + ot / 2)):
                if v >= 7:
                    ax3.text(x, y, f"{v:.0f}", va="center", ha="center", fontsize=7, color="white")
        ax3.set_yticks([1, 0]); ax3.set_yticklabels(["by count", "by signal"], fontsize=9)
        ax3.set_xlim(0, 100)
        ax3.set_xlabel("% — green analyte · blue reagent · red unexpl.", fontsize=7.3)
    ax3.set_title("Signal & peaks by role", loc="left", fontsize=11)

    # (d) assignments by ACTUAL ion channel (which adduct each peak was assigned on)
    adc = ctx.get("adduct_counts", {}); asig = ctx.get("adduct_signal", {})
    items = sorted(adc.items(), key=lambda kv: kv[1], reverse=True)
    ax4 = fig.add_axes([0.58, 0.47, 0.34, 0.17])
    y = list(range(len(items)))[::-1]
    ax4.barh(y, [v for _, v in items], color="#378ADD")
    ax4.set_yticks(y); ax4.set_yticklabels([k for k, _ in items], fontsize=8, family="monospace")
    xmax = max([v for _, v in items], default=1)
    for yi, (k, v) in zip(y, items):
        st = f" · {asig[k] * 100:.0f}% sig" if k in asig else ""
        ax4.text(v + xmax * 0.02, yi, f"{v} · {_ADDUCT_DESC.get(k, '')}{st}", va="center", fontsize=6.8)
    ax4.set_xlim(0, xmax * 1.9); ax4.set_xlabel("M0 count (a compound can appear in several channels)", fontsize=7.5)
    ax4.set_title("Reagent / ion channels assigned on", loc="left", fontsize=11)

    idn = ctx["tiers"].get("Assigned", 0); cn = ctx["tiers"].get("Candidate", 0)
    lines = [("h", "Reading this page"), ("gap", 0.3),
             ("b", f"• {idn} Assigned vs {cn} Candidate. Match score = the isotope-pattern match score of "
                   "the ion (0-1)."),
             ("b", "• Mass accuracy: ppm error of the matched peaks (boxes = IQR, line = median; "
                   "near 0 = well calibrated)."),
             ("b", "• Ion channel names the adduct each compound was assigned on. It counts a "
                   "compound once per adduct, so bright species recur across channels — read the"),
             ("b", "  signal % on the bars (e.g. protonation usually dominates the signal)."),
             ("b", "• Unexplained peaks are a third of the m/z bins but only a few % of the signal "
                   "(dim, near-noise)."),
             ("b", "• 'By role' splits explained signal into analyte (M0 + isotopes) vs the reagent "
                   "ion vs unexplained —"),
             ("b", "  so a reagent-dominated negative-mode spectrum isn't read as fully characterised.")]
    # the NH4->amine caveat only applies to positive urea-CIMS (where NH4 adducts
    # exist); never print it on a negative-mode (e.g. Br-) report.
    pos = any(("NH4" in str(k)) or ("CH4N2O" in str(k)) for k in ctx.get("adduct_counts", {}))
    if pos:
        lines += [("dim", "[M+NH4]+ is mass/isotope-identical to [M+H]+ of the +NH3 amine -- kept as NH4 only "
                          f"when its trace co-varies ({_amine_r_text(ctx)}) with the protonated/urea parent, else "
                          "re-read as the amine (a parsimony prior, not a measurement). Peak roles -> Methods page.")]
    else:
        lines += [("dim", "Peak roles are defined on the Methods page.")]
    _text_lines(fig, lines, y0=0.40, dy=0.029, bottom=0.05)
    _close(pdf, fig)


def _unlevelled_text(merged, *, see: str = "") -> str:
    """'N merged row(s) carry no level ...; they read tentative', with the reason
    each row's evidence gives: no file of the run calibrated the degeneracy
    window (`see` points at the run-level notice), no pooled pair holds the
    reading (a batch-level re-read), or another reason the evidence names.
    '' when every row carries a level."""
    from peaky.assignment import evidence as EV
    nl = merged["evidence_level"].isna() if "evidence_level" in merged.columns else pd.Series(dtype=bool)
    n = int(nl.sum())
    if not n:
        return ""
    ev = (merged.loc[nl, "evidence"].astype(str) if "evidence" in merged.columns
          else pd.Series("", index=merged.index[nl]))
    n_cal = int(ev.isin([EV.NO_RUN_WINDOW_TEXT, EV.NO_WINDOW_TEXT]).sum())
    n_pp = int((ev == EV.NO_POOLED_PAIR_TEXT).sum())
    from peaky.assignment.levels import records as _REC
    n_rec = int(ev.isin([_REC.RECORD_HELD_TEXT, _REC.RECORD_NOPAIR_TEXT]).sum())
    parts = [(n_cal, "because no file of the run calibrated the degeneracy window" + (f" ({see})" if see else "")),
             (n_pp, "because their reading exists in no pooled pair (a batch-level re-read)"),
             (n_rec, "because a record made them (a record is no measurement of its own ion)"),
             (n - n_cal - n_pp - n_rec, "for the reason their evidence gives" if "evidence" in merged.columns
              else "(the run records no reason)")]
    parts = [(k, why) for k, why in parts if k]
    if len(parts) == 1:
        return f"{n} merged row(s) carry no level {parts[0][1]}; they read tentative."
    return (f"{n} merged row(s) carry no level and read tentative: "
            + "; ".join(f"{k} {why}" for k, why in parts) + ".")


def claims(ctx, pdf):
    """What each merged formula lets a reader say (evidence.claim_class), read off
    its evidence level: identified / neutral / ion / tentative (+ the reagent and
    not-assessed buckets when the run has them), by merged row and by committed
    signal, with the tier split beside it and the brightest rows where tier and
    claim part. The tier is a separate verdict from the same columns: it is
    shown, never corrected. Skipped -- no page -- on a run without levels."""
    cc = ctx.get("claims")
    if not cc or not sum(cc.values()):
        return
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from peaky.assignment import evidence as EV
    from peaky.reporting.report import claim_levels
    merged = ctx["merged"]
    n = sum(cc.values())
    sig = ctx.get("claim_signal")
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.965, "Claims — what each formula lets you say", fontsize=15, weight="bold",
             color=INK)
    # three wrapped lines at most: the axes title below clears them
    _text_lines(fig, [("dim", "identified = 2c / 3c (3c: one known compound, on 4b or 4a) · neutral = 4a "
                              "(a positive fact) or 4b (by exclusion) · ion = 4c (the ion "
                              "composition; neutral / adduct open) · tentative = 5a, 5b or no level. Reagent and "
                              "not assessed (NA) are buckets beside the claims; the tier is shown beside them, "
                              "unchanged.")],
                y0=0.948, dy=0.0155, size=9.5)
    keys = _claim_keys(cc, sig)

    # (a) the claim split by merged row and by committed signal (coverage()'s bar style)
    bars = [("merged rows", [(c, 100 * cc.get(c, 0) / n) for c in keys])]
    if sig:
        bars.append(("committed signal", [(c, 100 * sig.get(c, 0.0)) for c in (*keys, "unmatched")]))
    h_ax = 0.035 * len(bars) + 0.01
    bot = 0.885 - h_ax                           # the axes title clears the two-line subtitle
    ax = fig.add_axes([0.22, bot, 0.70, h_ax])
    ys = list(range(len(bars)))[::-1]
    for y, (_lab, segs) in zip(ys, bars):
        left = 0.0
        for c, v in segs:
            ax.barh(y, v, left=left, color=_CLAIM_COLOUR[c], height=0.62)
            if v >= 7:
                ax.text(left + v / 2, y, f"{v:.0f}", va="center", ha="center", fontsize=7, color="white")
            left += v
    ax.set_yticks(ys); ax.set_yticklabels([lab for lab, _ in bars], fontsize=9)
    ax.set_ylim(-0.6, len(bars) - 0.4)
    ax.set_xlim(0, 100); ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("% of merged rows / of all per-file M0 height" if sig else "% of merged rows", fontsize=8)
    ax.set_title("Merged rows and committed signal by claim" if sig else "Merged rows by claim",
                 loc="left", fontsize=11)
    lkeys = keys + (["unmatched"] if sig else [])
    # the legend sits below the x label, outside the axes (never over the bars)
    fig.legend(handles=[Patch(color=_CLAIM_COLOUR[k], label=("no merged row" if k == "unmatched" else k))
                        for k in lkeys],
               loc="upper center", bbox_to_anchor=(0.57, bot - 0.045), ncol=len(lkeys), frameon=False,
               fontsize=8, handlelength=1.2, columnspacing=1.6)

    # (b) the table, the tier x claim crosstab, the rows where tier and claim part
    tb = ctx.get("claim_by_tier", {})
    sb = ctx.get("claim_signal_by_tier", {}) if sig else {}
    lines = [("h", "By claim"), ("gap", 0.3),
             ("m", f"{'claim':<14}{'n':>6}{'share':>7}{'signal':>8}{'Assigned':>10}{'Candidate':>11}"
                   f"{'ion-only':>10}   levels")]
    for c in keys:
        sg = f"{100 * sig.get(c, 0.0):>7.1f}%" if sig else f"{'-':>8}"
        lines.append(("m", f"{c:<14}{cc.get(c, 0):>6}{100 * cc.get(c, 0) / n:>6.0f}%{sg}"
                           f"{tb.get('Assigned', {}).get(c, 0):>10}{tb.get('Candidate', {}).get(c, 0):>11}"
                           f"{tb.get('ion-only', {}).get(c, 0):>10}   {claim_levels(c)}"))
    if sig:
        lines.append(("m", f"{'no merged row':<14}{'-':>6}{'-':>7}{100 * sig['unmatched']:>7.1f}%"))
    lines += [("gap", 0.6),
              ("h", "Tier × claim" + ("  (merged rows · % of committed signal)" if sb else "  (merged rows)")),
              ("gap", 0.3),
              ("m", f"{'':<12}" + "".join(f"{c:>15}" for c in keys))]
    for r, d in tb.items():
        if sb:
            cells = "".join(f"{d.get(c, 0):>8} {100 * sb.get(r, {}).get(c, 0.0):>5.1f}%" for c in keys)
        else:
            cells = "".join(f"{d.get(c, 0):>15}" for c in keys)
        lines.append(("m", f"{r:<12}{cells}"))

    row = _claim_row(merged)
    cl = (merged["claim"] if "claim" in merged.columns
          else merged["evidence_level"].map(EV.claim_class)).astype(str)
    at = (row == "Assigned") & (cl == "tentative")
    ci = (row == "Candidate") & (cl == "identified")
    mx = ctx.get("max_h_by_channel", {}) or {}
    # the merged ledger carries no height: rank by the channel's max cps (load_context),
    # else by ion score. Each direction is ranked on its own and gets 6 of the 12
    # rows, a slot one leaves unused going to the other, so neither hides the other
    if mx:
        rank = pd.Series([mx.get(k, 0.0) for k in zip(merged["neutral_formula"].astype(str),
                                                       merged["adduct"].astype(str))], index=merged.index)
        by, col = "the brightest {}", "max cps"
    elif "ion_score" in merged.columns:
        rank = pd.to_numeric(merged["ion_score"], errors="coerce").fillna(0.0)
        by, col = "the {} with the highest ion score", "score"
    else:
        rank, by, col = pd.Series(0.0, index=merged.index), "the first {}", ""
    n_at = min(int(at.sum()), max(6, 12 - int(ci.sum())))
    n_ci = min(int(ci.sum()), 12 - n_at)
    top = [*rank[at].sort_values(ascending=False, kind="mergesort").index[:n_at],
           *rank[ci].sort_values(ascending=False, kind="mergesort").index[:n_ci]]
    shown = (f"{n_at} of each" if n_at == n_ci else f"{n_at} and {n_ci}") if n_at and n_ci else str(len(top))
    lines += [("gap", 0.6), ("h", "Where tier and claim part"), ("gap", 0.3),
              ("b", f"{int(at.sum())} Assigned but tentative · {int(ci.sum())} Candidate but identified"
                    + (f" -- {by.format(shown)} below" if top else ""))]
    if top:
        lines.append(("m", f"{'m/z':>9}  {'neutral':<17}{'adduct':<16}{'tier':<11}{'level':<7}"
                           f"{'claim':<12}{col:>7}"))
        if mx:
            lines.append(("dim", "max cps = the brightest height of the channel "
                                 + ("in any sample of the full batch" if ctx.get("max_h_scope") == "batch"
                                    else "across the selected samples")))
        for i in top:
            r = merged.loc[i]
            nf, ad = str(r["neutral_formula"]), str(r["adduct"])
            lvs = str(r["evidence_level"]) if pd.notna(r.get("evidence_level")) else "-"
            last = _cps(mx.get((nf, ad))) if mx else f"{rank[i]:.2f}" if col else ""
            lines.append(("m", f"{float(r['mz']):>9.4f}  {nf[:16]:<17}{ad[:15]:<16}{str(r['tier']):<11}"
                               f"{lvs:<7}{cl[i]:<12}{last:>7}"))
    lines += [("gap", 0.6), ("h", "Reading this page"), ("gap", 0.3),
              ("b", "• The claim is read from the evidence level alone (Evidence levels page): identified = the "
                    "neutral formula has exactly one compound in the name universe, named by a lifting source "
                    "(the ion established and the split pinned: 3c), or the formula permits one structure (2c); "
                    "neutral = the neutral is established by a positive fact among the run's declared "
                    "reagent channels, with no named identity; ion = the ion composition is established, the "
                    "neutral / adduct split or the process stays open; tentative = a competitor ion is left, "
                    "a check rejected the reading, or the row has no level."),
              ("b", "• 'Neutral' holds for the declared channels only: a side channel the run keeps locked "
                    "(e.g. formate or acetate on a nitrate source) could re-read an [M-H]- ion as a cluster of "
                    "a smaller neutral; where one would, the row's evidence says 'side channels locked'."),
              ("b", "• The tier (Assigned / Candidate) is a separate verdict from the same ledger columns. "
                    "The two can disagree; neither is read off or corrected from the other.")]
    if sig:
        lines.append(("b", "• Committed signal: every per-file M0 height, credited with the claim of the "
                           "merged row for its (neutral, adduct). 'No merged row' is per-file signal whose "
                           "reading no merged row carries; it is not folded into tentative."))
    if "ion-only" in tb:
        lines.append(("b", "• Ion-only rows (the electron-attachment line beside an [M-H]- acid) count by "
                           "their level and have their own crosstab row, apart from their tier."))
    info = ctx.get("levels_info") or {}
    if cc.get(EV.CLAIM_NA):
        lines.append(("b", f"• {cc[EV.CLAIM_NA]} merged row(s) are {info.get('na_reason') or EV.LEVEL_MEANING['NA']}: "
                           "the scale needs an Orbitrap-class width model. They are no claim, not a tentative one."))
    if cc.get(EV.CLAIM_REAGENT):
        lines.append(("b", f"• {cc[EV.CLAIM_REAGENT]} merged row(s) are reagent ions or reagent clusters "
                           "(the reagent bucket, not levelled)."))
    if ctx.get("n_unlevelled") and info.get("old_scale"):
        from peaky.reporting.report import OLD_SCALE_NO_LEVEL
        lines.append(("b", f"• {ctx['n_unlevelled']} merged row(s) carry {OLD_SCALE_NO_LEVEL} (or no level at "
                           "all) and read tentative."))
    elif ctx.get("n_unlevelled"):
        lines.append(("b", "• " + _unlevelled_text(merged, see="see the Evidence levels page")))
    _text_lines(fig, lines, y0=bot - 0.085, dy=0.0178, size=9, bottom=0.04)
    _close(pdf, fig)


def evidence_levels(ctx, pdf):
    """What the evidence behind the merged formulas is worth (docs/EVIDENCE_LEVELS.md,
    the evidence scale): the histogram over the levels and the two buckets with
    its tier split, the meaning of each and the brightest row of each. A run the
    scale does not assess (NA) says so. Skipped -- no page -- on a run made
    before the column existed, so an older run's report is unchanged."""
    merged = ctx.get("merged")
    if merged is None or "evidence_level" not in merged.columns:
        return
    import matplotlib.pyplot as plt
    from peaky.assignment import evidence as EV
    from peaky.reporting.report import SCALE_NAME, scale_note
    info = ctx.get("levels_info") or {}
    lv = merged["evidence_level"].astype(object)
    counts = EV.summarize(lv)
    n_all = max(len(merged), 1)
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.965, "Evidence levels", fontsize=15, weight="bold", color=INK)
    _text_lines(fig, [("dim", f"What the evidence behind each committed formula is worth -- {SCALE_NAME}; 2c "
                              "ranks highest; 1 and the other level-2 codes (a standard, a library spectrum, MS2 diagnostics) are "
                              "never assigned")],
                y0=0.948, dy=0.0155, size=9.5)
    ax = fig.add_axes([0.11, 0.70, 0.80, 0.18])
    levels = [*EV.LEVELS, *EV.BUCKETS]
    vals = [counts.get(k, 0) for k in levels]
    ax.bar(range(len(levels)), vals, color=[_LEVEL_COLOUR.get(k, _SC.LEVEL_COLOUR_OTHER) for k in levels], width=0.6)
    for i, v in enumerate(vals):
        if v:
            ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, fontsize=9)
    ax.set_ylabel("merged rows", fontsize=9)
    ax.set_title("Merged rows by evidence level", loc="left", fontsize=11)
    # the brightest row per level: the merged ledger carries no height, so rank by
    # the per-file maximum per channel (load_context), else by match score
    mx = ctx.get("max_h_by_channel", {}) or {}
    lines = [("h", "By level"), ("gap", 0.3)]
    if ctx.get("levels_not_assessed"):
        lines += [("b", ctx["levels_not_assessed"]), ("gap", 0.3)]
    if counts.get("NA") and counts["NA"] == sum(counts.values()):
        reason = info.get("na_reason") or EV.LEVEL_MEANING["NA"]
        lines += [("b", f"{reason[:1].upper()}{reason[1:]}. The scale rates Orbitrap-class runs only; every "
                        "committed row of this run reads NA (claim 'not assessed'), which is no claim, not a "
                        "tentative one."), ("gap", 0.3)]
    lines.append(("m", f"{'level':<8}{'n':>6}{'share':>7}  {'Assigned':>8}{'Candidate':>10}   brightest row"))
    for k in levels:
        g = merged[lv == k]
        if not len(g):
            continue
        if mx:
            key = list(zip(g["neutral_formula"].astype(str), g["adduct"].astype(str)))
            rank = pd.Series([mx.get(kk, 0.0) for kk in key], index=g.index)
            top = g.loc[rank.idxmax()]
        elif "ion_score" in g.columns:
            top = g.sort_values("ion_score", ascending=False).iloc[0]
        else:
            top = g.iloc[0]
        na = int((g["tier"] == "Assigned").sum()) if "tier" in g.columns else 0
        nc = int((g["tier"] == "Candidate").sum()) if "tier" in g.columns else 0
        lines.append(("m", f"{k:<8}{len(g):>6}{100 * len(g) / n_all:>6.0f}%  {na:>8}{nc:>10}   "
                           f"{float(top['mz']):.4f} {top['neutral_formula']} {top['adduct']}"))
        lines.append(("dim", f"         {EV.LEVEL_MEANING[k]}"))
    n_na = int(lv.isna().sum())
    if n_na and info.get("old_scale"):
        from peaky.reporting.report import OLD_SCALE_NO_LEVEL
        lines.append(("dim", f"{n_na} merged row(s) carry {OLD_SCALE_NO_LEVEL} (or no level at all); they read "
                             "tentative."))
    elif n_na:
        lines.append(("dim", _unlevelled_text(merged, see="see above" if ctx.get("levels_not_assessed") else "")))
    note = scale_note(info)
    if note:
        lines.append(("dim", f"This run was {note}."))
    lines += [("gap", 0.6), ("h", "Reading this page"), ("gap", 0.3),
              ("b", "• A level rates one (neutral, adduct) pair over the run's files. Step 1: is the ion "
                    "established -- is any competitor ion left in the calibrated window once the isotope "
                    "tests have run (5a when one is)? Step 2: is the neutral / adduct split pinned, and by "
                    "what? Then a positive fact lifts a pinned split to 4a; a pinned split (4b or 4a) whose "
                    "neutral formula has exactly one compound in the installed name universe, named by a "
                    "lifting source, reads 3c (no positive fact needed; on a TOF with tof_3c_base = 4a only "
                    "on 4a; with no universe installed nothing reaches 3c by name, but the level option rule = legacy "
                    "keeps the pre-universe 3c). A split fact (the 15N "
                    "label, a route, the same-air partner) "
                    "measures the split; an ion fact (an own isotope line) confirms the ion only, and its split "
                    "stays by exclusion (fact_family). NH4 tracking is a tag only: it pins nothing."),
              ("b", "• 4b is the neutral by exclusion: the split is pinned and no positive fact is testable "
                    "(every name is a candidate unless the formula has exactly one named compound: then 3c, "
                    "on 4b). 4c is the ion only: the split is open or the channel "
                    "reads the ion only. 5b is a reading a check rejected, or one with nothing to enumerate or "
                    "test."),
              ("b", "• Each merged row carries the reasons (evidence), what would lift it (would_lift), the "
                    "competitors left and the tags -- facts that never unlock a level (routes, partners, "
                    "ladders, class lists, gate outcomes); routes, ladders and partners can anchor the "
                    "series exclusion that lifts a pair out of 5a."),
              ("b", "• The tier is not an input: levels and tiers come from the same columns and may "
                    "disagree. In a batch the level is computed on the pooled per-file ledgers and "
                    "stamped by (neutral, adduct) reading (merged_ledger.csv, tables/evidence_levels.csv).")]
    _text_lines(fig, lines, y0=0.645, dy=0.025, bottom=0.05)
    _close(pdf, fig)


def _class_label(kl: str) -> str:
    """The composition table's short label of a class (inorganic -> 'inorg.')."""
    from peaky.batch import composition as CMP
    return "inorg." if kl == CMP.INORGANIC else kl


def composition(ctx, pdf):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)            # text page FIRST, then the VK figure
    fig.text(0.08, 0.95, "Composition of the assigned peaks", fontsize=15, weight="bold", color=INK)
    from peaky.batch import composition as CMP
    comp = ctx.get("composition", {})
    het = ctx.get("hetero", {})
    ac = ctx.get("assigned_comp") or {}
    lines = [("h", f"Distinct neutral compounds by class ({ctx['n_neutrals']} total, every tier)"),
             ("gap", 0.3),
             ("dim", "by COUNT — each compound once, regardless of how bright it is")]
    for kl in (*CMP.ORGANIC_CLASSES, CMP.INORGANIC):
        if kl in comp:
            lines.append(("m", f"   {_class_label(kl):6s} {comp[kl]:>4}   "
                               f"({_share(comp[kl] / max(ctx['n_neutrals'], 1))})"))
    if ac.get("total", 0) > 0:
        of = ac.get("organic_frac") or {}
        lines += [("gap", 0.8),
                  ("h", "Assigned readings, weighted by signal"),
                  ("gap", 0.3),
                  ("dim", f"the {ac.get('n_readings', 0)} (neutral, adduct) readings held at tier Assigned, each "
                          "weighted by its summed per-file M0 height; Candidate readings are left out")]
        for kl in CMP.ORGANIC_CLASSES:
            if kl in of:
                lines.append(("m", f"   {kl:6s} {_share(of[kl]):>4} of the Assigned organic signal"))
        if ac.get("signal", {}).get(CMP.INORGANIC):
            lines.append(("m", f"   {_class_label(CMP.INORGANIC):6s} {_share(ac['inorganic_frac']):>4} of all "
                               "Assigned M0 signal (reagent / inorganic ions, kept apart)"))
    sh = ctx.get("shadow", {}); coll = ctx.get("comp_collapsed", {})
    if sh.get("n_shadowed") and ctx.get("positive"):    # the re-read is positive urea-CIMS only
        lines += [("gap", 0.8),
                  ("dim", f"Note: {sh['n_shadowed']} CHON neutrals share an exact NH3-shifted CHO twin that is"),
                  ("dim", "also assigned — mass-degenerate [M+NH4]+/[M+H]+ pairs from the amine re-read,"),
                  ("dim", f"counted twice. Read as their CHO parent: {coll.get('CHO','?')} CHO / "
                          f"{coll.get('CHON','?')} CHON ({sh['collapsed_neutrals']} distinct).")]
    lines += [("gap", 0.8),
              ("h", "Heteroatom additions (within the backbone classes above)"),
              ("gap", 0.3)]
    for k, v in het.items():
        lines.append(("m", f"   {k:24s} {v}"))
    present = "/".join(k for k in CMP.ORGANIC_CLASSES if k in comp)
    lines += [("gap", 0.8),
              ("dim", f"Si/F/halogen are folded into the {present or 'organic'} backbone, not split out"),
              ("dim", "(a siloxane with no N is CHO; a fluorinated species with N is CHON)."),
              ("dim", "Si = PDMS/silicone inlet bleed; F/halogen are reagent/contaminant ladders."),
              ("dim", "An inorganic neutral (inorg.: the reagent ion's own reading, an inorganic acid or"),
              ("dim", "peroxide, a carbon oxide, a cyanide / cyanate such as ICN or HNCO) is a class of its"),
              ("dim", "own, never CHO or CHON.")]
    _text_lines(fig, lines, y0=0.89, dy=0.028)
    _close(pdf, fig)
    if "vk" in ctx["fig"]:
        _image_page(pdf, ctx["fig"]["vk"], "")          # figure carries its own title


def scrutiny(ctx, pdf):
    """Assignments flagged for chemical-plausibility scrutiny (Candidate-tier only):
    high-heteroatom mass coincidences, implausibly carbon-rich skeletons, or a
    halogen in a positive-mode neutral. Flagged, NOT removed — listed so a reader
    can discount them. Renders only when something is flagged."""
    fl = ctx.get("flagged", [])
    if not fl:
        return
    import matplotlib.pyplot as plt
    intro = [("dim", f"{len(fl)} Candidate-tier neutral(s) whose formula looks more like a mass"),
             ("dim", "coincidence than a real molecule (many heteroatoms, very low H/C, or a"),
             ("dim", "wrong-mode halogen). Flagged for review, NOT removed; Assigned (isotope-"),
             ("dim", "scored) assignments are never flagged."),
             ("gap", 0.8)]
    intro += [("dim", "score=match · ppm=mass error · iso=confirmed isotopologues (0=none) · "
                      "the arrow marks where a chemically plausible alternative existed")]
    head = [("m", f" {'score':>5} {'ppm':>6} {'iso':>3}  {'neutral':<15} why  (-> sane alternative)"),
            ("gap", 0.2)]
    MAXW = 110                                     # hard cap so no row overflows the page width
    rows = []
    for d in fl:
        sc = f"{d['ion_score']:.2f}" if d.get("ion_score") is not None else "  -  "
        ppm = f"{d['ppm']:+.2f}" if d.get("ppm") is not None else "  -  "
        iso = str(d.get("iso", "?"))
        why = d["reason"]
        if d.get("sane_alt"):
            why = f"{why}  -> {d['sane_alt']}"
        line = f" {sc:>5} {ppm:>6} {iso:>3}  {d['neutral_formula']:<15} {why}"
        rows.append(("m", line if len(line) <= MAXW else line[:MAXW - 1] + "…"))
    PER = 34                                       # paginate so long flagged lists don't clip
    npages = max(1, (len(rows) + PER - 1) // PER)
    for pi in range(npages):
        fig = plt.figure(figsize=A4)
        ttl = "Assignments flagged for scrutiny" + ("" if npages == 1 else f"  (page {pi + 1}/{npages})")
        fig.text(0.06, 0.95, ttl, fontsize=15, weight="bold", color=INK)
        block = (intro if pi == 0 else []) + head + rows[pi * PER:(pi + 1) * PER]
        _text_lines(fig, block, x=0.055, y0=0.91, dy=0.0188, size=8.0)
        _close(pdf, fig)


def reference_lists(ctx, pdf):
    """Reference-list corroboration & rescue (renders only when the run's context
    unlocked a literature peaklist and something matched). Two findings: assigned
    Candidate neutrals corroborated by a published list, and UNEXPLAINED peaks that
    match a known formula by mass under the reagent adducts (leads to verify). A
    soft prior tagged with its source — never a measurement, never overrides a tier.
    Also writes tables/reflist_matches_<tag>.csv with the full match set."""
    rl = ctx.get("reflist")
    if not rl or (not rl.get("corroborated") and not rl.get("rescue")):
        return
    import matplotlib.pyplot as plt
    corr = rl["corroborated"]; rescue = rl["rescue"]
    # full match table to disk (nothing hidden behind the page cap)
    try:
        tab = PT.run_paths(ctx["out_dir"]).ensure().tables
        rows = [{"kind": "corroborated_candidate", "obs_mz": "", "neutral_formula": f,
                 "adduct": "", "ppm": "", "list": h[0]["list"],
                 "conditions": "|".join(h[0]["conditions"])} for f, h in corr.items()]
        rows += [{"kind": "unexplained_rescue", "obs_mz": m["obs_mz"],
                  "neutral_formula": m["formula"], "adduct": m["adduct"], "ppm": m["ppm"],
                  "list": m["list"], "conditions": m.get("name", "")} for m in rescue]
        pd.DataFrame(rows).to_csv(f"{tab}/reflist_matches_{ctx['tag']}.csv", index=False)
    except Exception:
        pass

    lines = [("dim", "Known-molecule peaklists unlocked by this run's context "
                     f"({', '.join(rl['tags']) or 'none'}):")]
    for c in rl["cites"]:
        c = c if len(c) <= 92 else c[:91] + "…"      # keep the cite on one line
        lines.append(("dim", f"  • {c}"))
    lines += [("gap", 0.6),
              ("h", f"Candidate assignments corroborated: {len(corr)} of {rl['n_candidate']}"),
              ("gap", 0.25),
              ("dim", "a Candidate-tier neutral whose formula is a published product of this system"),
              ("m", "   neutral            seen-in (conditions)")]
    for f, h in sorted(corr.items())[:12]:
        lines.append(("m", f"   {f:18s} {', '.join(h[0]['conditions'])}"))
    if len(corr) > 12:
        lines.append(("dim", f"   … +{len(corr) - 12} more (tables/reflist_matches_{ctx['tag']}.csv)"))

    nbest = sum(1 for m in rescue if abs(m["ppm"]) <= REFLIST_NEAR_PPM)
    lines += [("gap", 0.7),
              ("h", f"Unexplained peaks matching a known formula: {len(rescue)} of {rl['n_unexplained']}"),
              ("gap", 0.25),
              ("dim", f"matched BY MASS under the reagent adducts ({nbest} within {REFLIST_NEAR_PPM:g} ppm) — "
                      "LEADS to verify,"),
              ("dim", "not assignments; isotope/co-variation confirmation still required."),
              ("m", "    obs m/z     formula      adduct        ppm   identity")]
    for m in sorted(rescue, key=lambda x: abs(x["ppm"]))[:18]:
        nm = f"  {m['name']}" if m.get("name") else ""
        lines.append(("m", f"   {m['obs_mz']:9.4f}   {m['formula']:>10}   {m['adduct']:<12} "
                           f"{m['ppm']:+.2f}{nm}"))
    if len(rescue) > 18:
        lines.append(("dim", f"   … +{len(rescue) - 18} more (tables/reflist_matches_{ctx['tag']}.csv)"))
    lines += [("gap", 0.6),
              ("dim", "Soft prior: formula membership is literature evidence, not a measurement.")]
    chance = _reflist_chance_text(nbest, rl.get("null_near") or {})
    if chance:
        lines.append(("dim", chance))
    lines.append(("dim", "Larger-ppm matches are weaker and flagged by their ppm."))
    # paginate so the (variable-length) corroboration + rescue tables never clip
    PER = 40
    pages = [lines[i:i + PER] for i in range(0, len(lines), PER)] or [[]]
    for pi, chunk in enumerate(pages):
        fig = plt.figure(figsize=A4)
        ttl = "Reference-list corroboration & rescue" + (
            "" if len(pages) == 1 else f"  (page {pi + 1}/{len(pages)})")
        fig.text(0.08, 0.95, ttl, fontsize=15, weight="bold", color=INK)
        _text_lines(fig, chunk, y0=0.90, dy=0.0195, size=8.5)
        _close(pdf, fig)


#: the unidentified-lines section lists at most this many rows (the table holds them all)
UNIDENTIFIED_TOP = 50


def _tried_summary(cell, width: int = 46) -> str:
    """The shortest readable summary of a row's `readings_tried` (unidentified.py):
    the first tried reading and its gate, '+n more' for the rest; '-' for none."""
    try:
        tried = json.loads(cell) if isinstance(cell, str) and cell else []
    except ValueError:
        tried = []
    if not tried:
        return "-"
    d = tried[0]
    what = f"{d.get('neutral')} {d.get('adduct')}" if d.get("neutral") else "no reading"
    gate = str(d.get("blocked_by") or "")
    txt = f"{what}: {gate}" if gate else what
    more = f" (+{len(tried) - 1})" if len(tried) > 1 else ""
    room = width - len(more)
    return (txt if len(txt) <= room else txt[:room - 1] + "…") + more


def load_unidentified(out_dir: str):
    """tables/unidentified.csv (or .csv.gz) of a run, None when the run has none."""
    tab = PT.run_paths(out_dir).tables
    for name in ("unidentified.csv", "unidentified.csv.gz"):
        p = os.path.join(tab, name)
        if os.path.exists(p):
            return pd.read_csv(p, low_memory=False)
    return None


def unidentified(ctx, pdf):
    """Unidentified bright lines (batch/unidentified.py, tables/unidentified.csv):
    the bright per-file lines no batch output explains -- unexplained, an isotope
    child or artifact of a parent the merged ledger does not hold Assigned, or a
    reading the merge dropped -- with the count by why and the brightest
    UNIDENTIFIED_TOP rows (x the noise edge, why, the shortest summary of the
    readings tried). Renders when the run wrote the table."""
    t = load_unidentified(ctx["out_dir"])
    if t is None:
        return
    import matplotlib.pyplot as plt
    by = t["why"].value_counts().to_dict() if len(t) else {}
    lines = [("dim", "Every bright line (>= 5x its file's noise edge in a selected file) that no batch output explains:"),
             ("dim", "unexplained in its file, an isotope child or artifact of a parent the merged ledger does not hold"),
             ("dim", "Assigned, or a reading the merge dropped with no row left at its m/z. Diagnostics, never a tier."),
             ("gap", 0.5),
             ("h", f"Unidentified bright lines: {len(t)}"),
             ("dim", "  " + " · ".join(f"{k} {by.get(k, 0)}" for k in
                                     ("no_formula", "all_blocked", "orphan_iso_child", "orphan_artifact",
                                      "vote_dropped"))),
             ("gap", 0.4)]
    if len(t):
        lines.append(("m", f"   {'m/z':>10} {'x edge':>7} {'files':>5}  {'why':<16} {'13C':>4}  readings tried"))
        top = t.sort_values(["x_edge_max", "mz"], ascending=[False, True], na_position="last").head(UNIDENTIFIED_TOP)
        for r in top.itertuples(index=False):
            c13 = "" if pd.isna(r.c13_count) else f"{float(r.c13_count):.0f}"
            x = "" if pd.isna(r.x_edge_max) else f"{float(r.x_edge_max):.0f}"
            lines.append(("m", f"   {float(r.mz):10.4f} {x:>7} {int(r.n_files_present):>5}  {str(r.why):<16} "
                               f"{c13:>4}  {_tried_summary(r.readings_tried)}"))
        if len(t) > UNIDENTIFIED_TOP:
            lines.append(("dim", f"   … +{len(t) - UNIDENTIFIED_TOP} more (tables/unidentified.csv)"))
    PER = 44
    pages = [lines[i:i + PER] for i in range(0, len(lines), PER)] or [[]]
    for pi, chunk in enumerate(pages):
        fig = plt.figure(figsize=A4)
        ttl = "Unidentified bright lines" + ("" if len(pages) == 1 else f"  (page {pi + 1}/{len(pages)})")
        fig.text(0.06, 0.95, ttl, fontsize=15, weight="bold", color=INK)
        _text_lines(fig, chunk, x=0.055, y0=0.91, dy=0.0188, size=8.0)
        _close(pdf, fig)


def gka(ctx, pdf):
    """GKA homologous-series findings — a small-multiple grid of Kendrick
    mass-defect plots, one per repeat-unit family (alkyl / oxidation / alkoxylate
    / siloxane / fluorinated), each rotated to flatten its own series into
    horizontal ladders. The print counterpart of the interactive rotating-GKA
    widget. Rendered on demand from the merged ledger (neutral_formula only)."""
    from peaky.reporting import gka_figure as GK
    merged = ctx.get("merged")
    if merged is None or "neutral_formula" not in getattr(merged, "columns", []) \
            or not len(merged):
        return
    fig_dir = ctx.get("fig_dir") or ctx["out_dir"]
    os.makedirs(fig_dir, exist_ok=True)
    png = os.path.join(fig_dir, f"gka_{ctx['tag']}.png")
    GK.render_gka(merged, png, title=ctx.get("batch_name") or ctx["label"], top_chains=None)
    ctx["fig"]["gka"] = png
    _image_page(pdf, png, "")           # figure carries its own title


def qc_massdefect(ctx, pdf):
    """Two-panel mass-defect / mass-error QC figure, rendered from the BRIGHTEST
    selected sample's FULL ledger (all roles, incl iso_child + unexplained) —
    NOT the M0-only merged ledger. Panel (a): mass defect vs m/z over the five
    tier/role categories (Assigned/Candidate · parent/iso-child + unexplained);
    panel (b): ppm mass error vs m/z for the Assigned + Candidate M0 rows with a
    0-line and a linear trend (a calibration-drift read). Skips when there is no
    per-file ledger to source from."""
    from peaky.reporting import qc_figure as QC
    led = ctx.get("bright_ledger")
    if led is None or not len(led) or "mz" not in getattr(led, "columns", []):
        return
    fig_dir = ctx.get("fig_dir") or ctx["out_dir"]
    os.makedirs(fig_dir, exist_ok=True)
    png = os.path.join(fig_dir, f"massdefect_masserror_{ctx['tag']}.png")
    QC.render_qc(led, png, title=ctx.get("batch_name") or ctx["label"])
    ctx["fig"]["qc"] = png
    _image_page(pdf, png, "")           # figure carries its own title


def families(ctx, pdf):
    for p in ctx["fig"].get("changing", []):
        _image_page(pdf, p, "")                         # A4-portrait page, own title
    cc = ctx.get("changing_csv")
    if cc is None or not len(cc):
        return
    import matplotlib.pyplot as plt
    from peaky.chem import chemistry as C
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.93, "Analyte families (temporal clusters)", fontsize=15, weight="bold", color=INK)
    sizes = cc.groupby("cluster").size().sort_values(ascending=False)
    big = [c for c in sizes.index if sizes[c] >= 3]      # only the PLOTTED clusters
    singletons = int((sizes < 3).sum())
    lines = [("h", f"Co-varying clusters ({len(big)} with >=3 members)"), ("gap", 0.3),
             ("dim", "members = ion channels (a neutral's [M+H]+ / cluster / adduct ions are clustered "
                     "separately — they often don't co-vary; see the per-cluster workbook for the breakdown)"),
             ("gap", 0.3),
             ("m", "  cluster   n   median O/C   top neutral formulas (by intensity)"),
             ("gap", 0.2)]
    for cid in big:
        g = cc[cc.cluster == cid]
        ocs = [cnt.get("O", 0) / cnt.get("C", 1) for cnt in
               (C.parse_formula(str(f)) for f in g["neutral_formula"]) if cnt.get("C", 0)]
        oc = np.median(ocs) if ocs else float("nan")
        top = ", ".join(g.sort_values("median_cps", ascending=False)["neutral_formula"]
                        .dropna().astype(str).drop_duplicates().head(4))
        lines.append(("m", f"  {int(cid):>5}   {len(g):>2}     {oc:>5.2f}      {top}"))
    if singletons:
        lines += [("gap", 0.5),
                  ("dim", f"+ {singletons} singleton / <3-member peaks — shown together in the "
                          "last 'remaining peaks' panel of the changing-cluster figure.")]
    _text_lines(fig, lines, y0=0.86, dy=0.026, size=9)
    _close(pdf, fig)


def changers(ctx, pdf):
    """Large standalone changes: single channels that change a lot (>= fold) with no
    family — pulled out so they're not buried in the flat panel (user-requested).
    A4-portrait pages (own title), embedded like the other cluster figures."""
    for p in ctx["fig"].get("changers", []):
        _image_page(pdf, p, "")             # fit-to-A4 (the PNG is already A4 portrait)


def _cps_text(v) -> str:
    """A clustering floor in cps for the page text: whole cps from 100 up, 3
    significant figures below (a TOF floor of 0.47 cps must not print as '0')."""
    v = float(v)
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def _unexplained_gate_page(ctx, pdf):
    """Caption page placed JUST BEFORE the unexplained-cluster figures: spells out
    the brightness/persistence/variation gates and the live funnel, so a reader at
    the figure understands why only a fraction of the unexplained peaks are drawn
    (the rest are dim/sparse/flat and listed only in the CSV)."""
    import matplotlib.pyplot as plt
    cs = ctx.get("clusters", {})
    un = cs.get("unassigned", {}); g = cs.get("gates", {})
    if not un:
        return
    tag = ctx["tag"]
    nbins = un.get("n_ts_bins"); nany = un.get("n_unassigned_any")
    ngate = un.get("n_after_brightness_persistence"); nvary = un.get("n_varying_plotted")
    nflat = un.get("n_flat_bunched"); ncl = un.get("n_clusters")
    dropped = (nany - ngate) if (nany is not None and ngate is not None) else None
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.95, "Unexplained peaks — how this set is gated", fontsize=15,
             weight="bold", color=INK)
    lines = [
        ("b", f"Of {nbins} m/z bins in the time series, {nany} match no assigned species"),
        ("b", f"(M0 / isotope / reagent / artifact) within {g.get('match_tol_ppm', 8):.0f} ppm. To be TRACKED over"),
        ("b", "time a bin must additionally clear two bars:"),
        ("gap", 0.4),
        ("m", f"   • brightness:  median ≥ {_cps_text(g.get('unassigned_median_cps_floor', 50))} cps"),
        ("m", f"   • persistence: detected in ≥ {g.get('min_trace_points', 8)} of the time points"),
        ("gap", 0.4),
        ("b", f"{ngate} bins pass. These are then split by time behaviour:"),
        ("gap", 0.3),
    ]
    nunion = un.get("n_entered_union")
    if nunion:
        lines += [
            ("m", f"   • {nunion} UNIFIED — present in ≥ {g.get('union_presence_min', 0.3):.0%} of samples and not an"),
            ("m", "                isotope satellite; these join the SAME clustering as the"),
            ("m", f"                assigned channels ({un.get('n_in_families', 0)} landed in co-varying families,"),
            ("m", "                legend '? m/z'). Isotope satellites rejected: "
                  f"{un.get('n_isotope_rejected', 0)}."),
        ]
    # the top_n cap (clusters_summary 'unassigned_top_n'): bins over it moved out of
    # the union / were not drawn; listed so the funnel still adds up
    topn = g.get("unassigned_top_n")
    nuover = un.get("n_union_over_cap") or 0
    nvover = un.get("n_varying_over_cap") or 0
    if nuover:
        lines += [
            ("m", f"   • {nuover} more qualified for the union but were over the cap of the"),
            ("m", f"                {topn} brightest (by median); they take the split below."),
        ]
    lines += [
        ("m", f"   • {nvary} VARYING  — a sustained change (cv ≥ {g.get('varying_cv_min', 0.3):.2f}) or a transient"),
        ("m", f"                burst (peak/median ≥ {g.get('varying_burst_range', 1.7):.1f}); drawn individually,"),
        ("m", f"                grouped into {ncl} co-varying cluster(s)."),
    ]
    if nvover:
        lines += [
            ("m", f"   • {nvover} more VARYING bins passed every gate but are NOT drawn: only"),
            ("m", f"                the {topn} brightest (by median) are clustered; the rest are"),
            ("m", f"                flagged over_cap in tables/clusters_unassigned_{tag}.csv."),
        ]
    lines += [
        ("m", f"   • {nflat} FLAT / non-varying — bunched into one faint median-only panel."),
    ]
    if dropped:
        lines += [
            ("gap", 0.6),
            ("dim", f"The {dropped} bins below the brightness/persistence bar are dim, sparse,"),
            ("dim", "near-noise peaks — little signal, no trackable shape. They are NOT plotted;"),
            ("dim", f"the full membership of the gated set is in tables/clusters_unassigned_{tag}.csv."),
        ]
    lines += [("gap", 0.8),
              ("dim", "(Parameter values are listed on the Methods page.)")]
    _text_lines(fig, lines, y0=0.88, dy=0.030, size=10)
    _close(pdf, fig)


def clusters(ctx, pdf):
    for p in ctx["fig"].get("flat", []):
        _image_page(pdf, p, "")                         # A4-portrait pages, own titles
    un = ctx["fig"].get("unassigned", [])
    if un:
        _unexplained_gate_page(ctx, pdf)                # explain the funnel first
        for p in un:
            _image_page(pdf, p, "")


def _sample_preview(samples, *, n_rows: int = 8, n_cover: int = 5, n_residual: int = 3) -> list:
    """The cover's sample rows: the first `n_rows` picks as before -- unless the
    residual stage added files, in which case both stages get a share (up to
    `n_cover` cover/pad rows, then up to `n_residual` residual rows, each
    followed by an "and N more" line when truncated) so the extra files are
    visible on the cover without growing the block. `samples` is the
    (name, role) list read from tables/selected_samples.csv."""
    rows = [(str(n), str(r)) for n, r in samples]
    res = [x for x in rows if x[1] == "residual"]
    if not res:
        return [("m", f"   {name}   [{role}]") for name, role in rows[:n_rows]]
    cov = [x for x in rows if x[1] != "residual"]
    out = []
    for group, quota, label in ((cov, n_cover, "cover"), (res, n_residual, "residual")):
        out += [("m", f"   {name}   [{role}]") for name, role in group[:quota]]
        if len(group) > quota:
            out.append(("m", f"   … and {len(group) - quota} more {label} files"))
    return out


def _residual_floor_text(r: dict) -> str:
    """'S/N ≥ 5' / '1000 cps' / both, from the residual block's `floor` record
    (`batch_summary.json['selection']['residual']`; a run before the coverage rule
    recorded an edge multiple, `min_x_edge`)."""
    f = r.get("floor") or {}
    parts = []
    if f.get("min_sn") is not None:
        parts.append(f"S/N ≥{f['min_sn']:g}")
    if f.get("min_x_edge") is not None:
        parts.append(f"{f['min_x_edge']:g}× the sample's noise edge")
    if f.get("min_cps") is not None:
        parts.append(f"{f['min_cps']:g} cps")
    return " and ".join(parts) or "no floor"


def _residual_cover_text(bsel: dict) -> str:
    """The cover page's clause for the residual stage (empty when the run had
    none): how many of the bins the cover left behind were bright enough to
    target, and how many extra files that took."""
    r = bsel.get("residual") or {}
    if not r:
        return ""
    k, nb = r.get("k", 0), r.get("n_bins_residual", 0)
    if not nb:
        return (f" Residual stage: none of the {r.get('n_uncovered', 0)} bright units in no assigned "
                f"file ({_residual_floor_text(r)}) is unexplained — no extra file.")
    return (f" Residual stage: {nb} of the {r.get('n_uncovered', 0)} units bright "
            f"({_residual_floor_text(r)}) in no assigned file are unexplained"
            + (f" ({r['n_sidelobe']} confirmed sidelobe(s) dropped)" if r.get("n_sidelobe") else "")
            + f"; {k} extra file(s), each where "
            f"its units are bright at ≥{r.get('frac_of_max', 0.5):.0%} of their maximum S/N, cover "
            f"{r.get('coverage_of_residual', 0):.0%} of them (stopped on "
            f"{r.get('stop_reason', '?')}).")


def _selection_lines(ctx) -> list:
    """The Methods-page bullet for how the assigned subset was chosen, rendered
    from `batch_summary.json['selection']` (the recorded selector — never a
    hard-coded rule, so the page cannot go stale against the code). One line per
    statement; `_text_lines` wraps them to the page width."""
    if ctx.get("n_files", 1) <= 1:
        return [("b", "• Single sample assigned: no subset selection, no merge.")]
    b = (ctx.get("batch") or {}).get("selection") or {}
    if b.get("method") != "presence-cover":
        return [("b", "• Sample subset: the assigned files were merged by m/z; this run's "
                      "batch_summary.json carries no selection record.")]
    out = [
        ("b", f"• Sample selection: greedy presence set-cover — k = {b.get('k', '?')} of "
              f"{b.get('n_samples', '?')} samples cover {b.get('achieved_coverage', 0):.0%} "
              f"of the {b.get('n_bins', '?')} m/z bins present in "
              f"≥{b.get('min_prevalence', 2)} samples (no height floor; bins at "
              f"{b.get('tol_ppm', '?')} ppm, the merge tolerance), then merged by m/z — "
              "a single averaged file misses analytes present only part of the run."),
        ("b", f"• Selection stopped on '{b.get('stop_reason', '?')}' "
              f"(k_min {b.get('k_min', '?')}, k_max {b.get('k_max', '?')}, min gain "
              f"{b.get('min_gain', 0):.1%} of the bins)."),
    ]
    if b.get("stop_reason") == "k_max":
        out.append(("b", f"• WARNING: the k_max={b.get('k_max')} budget bound while the batch was "
                         f"still gaining ({b.get('next_gain', 0):.2%} of the bins per extra "
                         "sample) — coverage is incomplete; raise --k-max."))
    e = b.get("episodes") or {}
    if e:
        u = e.get("universe") or {}
        cap = e.get("k_max")
        out.append(("b", f"• Episode stage: {e.get('n_episodes', 0)} short bright episode(s) "
                         f"({u.get('n_episodic', 0)} bins present in {u.get('min_n', 3)}–"
                         f"{u.get('n_max', 19)} samples at ≥{u.get('min_lift', 5):g}× their baseline "
                         f"and detected at S/N ≥{u.get('bright_sn', 3):g} at their peak, grouped by time "
                         f"overlap). Coverage rule: every such unit peaking at S/N ≥{e.get('min_sn', 5):g} "
                         f"({e.get('n_qualifying_bins', 0)}) has its peak spectrum assigned, with "
                         f"its episode's peak sample and up to {u.get('n_neighbours', 2)} neighbours: "
                         f"{e.get('n_wanted', 0)} wanted file(s), {e.get('n_free', 0)} already selected, "
                         f"{e.get('k', 0)} added ("
                         + ("no cap" if cap is None else f"cap {cap}")
                         + f"), stopped on '{e.get('stop_reason', '?')}'. "
                         "Episode files are assigned with the cover's (tables/episodes.csv)."))
        if e.get("stop_reason") == "k_max":
            out.append(("b", f"• WARNING: the cap k_episode_max={cap} left {e.get('n_over_budget', 0)} "
                             "wanted file(s) out: the coverage rule does not hold for this run."))
    r = b.get("residual") or {}
    if r:
        cap = r.get("k_max")
        out.append(("b", f"• Residual stage: of the {r.get('n_universe', 0)} units bright "
                         f"({_residual_floor_text(r)}) somewhere, {r.get('n_uncovered', 0)} were bright in no "
                         f"assigned file; {r.get('n_explained', 0)} are explained by the "
                         f"whole-batch stamp, {r.get('n_below_floor', 0)} sit under an absolute floor; the "
                         f"remaining {r.get('n_bins_residual', 0)} were targeted — a sample counts for a "
                         f"unit only where it is bright at ≥{r.get('frac_of_max', 0.5):.0%} of "
                         f"its maximum S/N (and above that file's admission gate); "
                         f"{r.get('k', 0)} extra file(s) cover {r.get('coverage_of_residual', 0):.0%} "
                         f"of them, stopped on '{r.get('stop_reason', '?')}' ("
                         + ("no cap" if cap is None else f"cap {cap}")
                         + "). Merged rows carry `stage` = cover | residual (the stage that first held the ion)."))
        rule = b.get("rule") or {}
        if rule:
            nh = rule.get("not_held") or {}
            last = list((rule.get("held") or {}).values())[-1:] or [{"share": 1.0}]
            out.append(("b", f"• Coverage rule: {rule.get('n_universe', 0)} units reach S/N "
                             f"≥{rule.get('bright_sn', 5):g} in some spectrum; {last[0]['share']:.1%} are held "
                             "(bright in an assigned spectrum)"
                             + ("." if not nh.get("n") else
                                f"; {nh['n']} are not ("
                                + ", ".join(f"{k} {v}" for k, v in (nh.get("by_reason") or {}).items())
                                + "; tables/rule_not_held.csv).")))
        if r.get("n_sidelobe") or r.get("n_suspect"):
            out.append(("b", f"• Sidelobe guard: {r.get('n_sidelobe', 0)} candidate bin(s) whose height "
                             "ratio to a ≥100× brighter neighbour within 12 mDa is locked across "
                             "≥20 samples were dropped as ringing sidelobes (a file would only "
                             f"label them artifacts); {r.get('n_suspect', 0)} met only the static "
                             "rule in the sample where they peak and were targeted last."))
    return out


def methods(ctx, pdf):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)
    fig.text(0.08, 0.93, "Methods & caveats", fontsize=15, weight="bold", color=INK)
    lines = [
        ("h", "Pipeline"), ("gap", 0.3),
        *_selection_lines(ctx),
        ("b", f"• Each file: multi-pass formula assignment, {_scorer_text(ctx)}, isotope-envelope "
              "completion, calibrated tiering."),
        ("b", "• Clusters: log-correlation (raw or reagent-normalised) of the full-batch"),
        ("b", "  time series, complete-linkage at r>0.6 (signed distance keeps anti-phase apart)."),
        ("gap", 0.5),
        ("dim", f"Parameters: m/z merge tol {ctx.get('batch', {}).get('tol_ppm', 6.0)} ppm · "
                f"cluster r>0.6 · amine co-variation {_amine_r_text(ctx)}."),
    ]
    g = ctx.get("clusters", {}).get("gates", {})
    if g:
        if g.get("entry_gate") == "episode":
            assigned_rule = [
                ("b", f"• An assigned channel is TRACKED only if detected (nonzero) in ≥{g.get('min_consecutive_bins', 3)} consecutive"),
                ("b", f"  time bins — a real episode, not a sporadic spike (unexplained bins ≥{_cps_text(g['unassigned_median_cps_floor'])} cps median)."),
            ]
        else:
            assigned_rule = [
                ("b", f"• A bin/channel is TRACKED only if detected in ≥{g['min_trace_points']} time points and above the"),
                ("b", f"  brightness floor (unexplained ≥{_cps_text(g['unassigned_median_cps_floor'])} cps median; "
                      f"assigned ≥{_cps_text(g['assigned_clustering_floor_cps'])} cps)."),
            ]
        lines += [
            ("gap", 0.6),
            ("h", "Time-series gating (cluster & unexplained figures)"), ("gap", 0.3),
            *assigned_rule,
            ("b", f"• 'Varying' = cv ≥ {g['varying_cv_min']:.2f} OR transient peak/median ≥ {g['varying_burst_range']:.1f}; "
                  "flat traces are bunched."),
            ("b", f"• Clusters: correlation r > {g['cluster_corr_r']:.1f} (complete linkage), near-identical shapes"),
            ("b", f"  merged at r ≥ {g['merge_corr_r']:.2f}, minimum {g['min_cluster_members']} members; "
                  f"standalone ≥{g['big_change_fold']:g}× changers surfaced separately."),
            ("b", f"• Unexplained = bins matching no assigned species within {g['match_tol_ppm']:.0f} ppm "
                  "(see the gate page)."),
        ]
    lines += [
        ("gap", 1),
        ("h", "Peak roles"), ("gap", 0.3),
        ("b", "• M0 = an assigned compound's monoisotopic peak (the identification)."),
        ("b", "• iso_child = its isotope satellite (13C / 81Br / 37Cl ...)."),
        ("b", "• reagent = reagent-ion / reagent-cluster peaks (e.g. Br3-)."),
        ("b", "• artifact = instrument peaks (FT ringing / sidelobes of a bright peak)."),
        ("b", "• unexplained = no confident formula."),
        ("gap", 1),
        ("h", "Caveats"), ("gap", 0.3),
        ("b", "• Report coverage both by count and by signal — they differ a lot."),
        ("b", "• 'Unexplained' is dominated by small near-noise peaks (low signal)."),
        ("b", "• Confidence (Assigned/Candidate) applies to M0 compounds only."),
        ("b", "• Mass-degenerate peaks can flip formula across files (see jitter)."),
    ]
    if ctx.get("claims"):
        from peaky.reporting.report import SCALE_NAME
        lines += [("b", "• The claim (identified / neutral / ion / tentative) is read from the evidence level alone"),
                  ("b", f"  ({SCALE_NAME}) and can disagree with the tier; both are shown side by side"),
                  ("b", "  (Claims page). NA = not assessed on this instrument class (no claim).")]
    rf = ctx.get("role_signal_frac", {})
    if rf.get("reagent", 0) >= 0.05:
        lines += [("b", f"• The reagent ion carries ~{rf['reagent']*100:.0f}% of the signal; "
                        "'explained signal'"),
                  ("b", "  is split into analyte vs reagent on the quality page.")]
    if any(("NH4" in str(k)) or ("CH4N2O" in str(k)) for k in ctx.get("adduct_counts", {})):
        lines += [("b", "• Positive urea-CIMS: [M+NH4]+ adducts are mass/isotope-identical to the protonated "
                        "+NH3 amine; uncorroborated ones are re-read as the amine (an NH4 adduct is kept when "
                        f"its trace co-varies with its parent, {_amine_r_text(ctx)}), which raises the CHON "
                        "count — a parsimony prior, not a measurement (see Composition for the degeneracy "
                        "it leaves).")]
    _text_lines(fig, lines, y0=0.92, dy=0.0216, size=9.5)
    if ctx.get("generated"):
        fig.text(0.08, 0.035, f"peaky · generated {ctx['generated']}", fontsize=8, color=GREY)
    _close(pdf, fig)


def assignments_table(ctx, pdf):
    """Appendix — EVERY assigned compound, with its ion channels and the isotopes
    confirmed on each. One row per (neutral, channel): a compound assigned on
    several adducts lists each channel separately, with the neutral printed once
    per group. Channels are ordered within a compound; compounds are ordered by
    neutral mass. 'isotopes' = the isotopologue labels the scorer confirmed for
    that channel (union across the selected files). Paginated; the full data
    is also in merged_ledger.csv + the per-file ledgers."""
    import matplotlib.pyplot as plt

    from peaky.chem import chemistry as C
    merged = ctx.get("merged")
    if merged is None or not len(merged) or "neutral_formula" not in merged.columns:
        return
    iso = ctx.get("iso_by_channel", {})
    max_h = ctx.get("max_h_by_channel", {})
    df = merged.copy()
    df["neutral_formula"] = df["neutral_formula"].astype(str)
    df["adduct"] = df["adduct"].astype(str)

    def _nmass(f):
        try:
            return C.neutral_mass(f)
        except Exception:
            return float("inf")
    nm = {f: _nmass(f) for f in df["neutral_formula"].unique()}
    df["_nm"] = df["neutral_formula"].map(nm)
    df = df.sort_values(["_nm", "mz"], kind="mergesort")

    # fixed-width monospace columns (A4 portrait fits ~130 mono chars at size 6.5 from
    # x=0.06 to a 0.07 right margin); the claim column ('not assessed' + a space)
    # widens the row to 126 chars and the isotopes field keeps its 36
    has_claim = bool(ctx.get("claims")) and "claim" in df.columns
    NW, AW, IW = 15, 19, 36                  # neutral / adduct / isotopes field widths
    CW = 13 if has_claim else 0
    _scope = ("brightest height of the channel in ANY sample of the full batch"
              if ctx.get("max_h_scope") == "batch"
              else "brightest height of the channel across the selected samples")
    head = (f"{'neutral':<{NW}}{'m/z':>10}  {'channel':<{AW}}{'tier':<11}"
            + (f"{'claim':<{CW}}" if has_claim else "")
            + f"{'score':>6}{'max cps':>8}{'  f':>4}  isotopes")
    mo_pairs = ctx.get("mass_only_pairs") or set()
    rows: list = [("m", head),
                  ("dim", f"  max cps = {_scope} · f = files seen · isotopes = confirmed"
                          + (" · claim = read from the evidence level" if has_claim else ""))]
    if mo_pairs:                             # the TOF mass-only marker's legend, on every page
        rows.append(("dim", f"  {MASS_ONLY_MARK} = TOF mass-only flag: no attached isotope line of the neutral's "
                            "own elements in any Assigned file (tier unchanged)"))
    last = None
    for _, r in df.iterrows():
        nf, ad = r["neutral_formula"], r["adduct"]
        shown = "" if nf == last else (nf if len(nf) <= NW else nf[:NW - 1] + "…")
        last = nf
        labs = sorted(iso.get((nf, ad), ()), key=lambda s: (len(s), s))
        itxt = ", ".join(labs)
        if len(itxt) > IW:
            itxt = itxt[:IW - 1] + "…"
        sc = r.get("ion_score")
        scs = f"{float(sc):.2f}" if pd.notna(sc) else "  - "
        tier = str(r.get("tier", ""))[:9] + (MASS_ONLY_MARK if (nf, ad) in mo_pairs else "")
        nf_files = r.get("n_files", "")
        adv = ad if len(ad) <= AW else ad[:AW - 1] + "…"
        ih = _cps(max_h.get((nf, ad)))
        clm = f"{str(r.get('claim', '')):<{CW}}" if has_claim else ""
        rows.append(("m", f"{shown:<{NW}}{float(r['mz']):>10.4f}  {adv:<{AW}}"
                          f"{tier:<11}{clm}{scs:>6}{ih:>8}{str(nf_files):>4}  {itxt}"))

    header, body = rows[:3 if mo_pairs else 2], rows[3 if mo_pairs else 2:]
    PER = 50
    npages = max(1, (len(body) + PER - 1) // PER)
    n_neutrals = df["neutral_formula"].nunique()
    for pi in range(npages):
        fig = plt.figure(figsize=A4)
        ttl = f"Appendix — assigned compounds: channels & isotopes"
        if npages > 1:
            ttl += f"   (page {pi + 1}/{npages})"
        fig.text(0.06, 0.965, ttl, fontsize=13, weight="bold", color=INK)
        if pi == 0:
            fig.text(0.06, 0.945, f"{len(df)} channels across {n_neutrals} distinct neutral "
                     f"compounds ({ctx['n_m0']} M0 assignments)", fontsize=9, color=GREY)
        _text_lines(fig, header + body[pi * PER:(pi + 1) * PER],
                    x=0.06, y0=0.925, dy=0.0172, size=7.0)
        _close(pdf, fig)


SECTIONS = [cover, claims, findings, coverage, evidence_levels, composition, scrutiny, reference_lists,
            unidentified, gka, qc_massdefect, families, changers, clusters, methods, assignments_table]


def build(out_dir: str, *, tag: str, label: str, ts_path: str | None = None,
          out_pdf: str | None = None, generated: str = "", batch_name: str | None = None,
          dataset: str | None = None,
          run_id: str | None = None, sections=SECTIONS) -> str:
    """Build the PDF report for one batch run. `out_dir` holds the run artifacts.
    `batch_name` titles the report (else taken from the TS, else the reagent label).
    `run_id` (the timestamped run folder name) is stamped on the cover as the Report ID."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    ctx = load_context(out_dir, tag=tag, label=label, ts_path=ts_path,
                       generated=generated, batch_name=batch_name, dataset=dataset,
                       run_id=run_id)
    if out_pdf is None:
        # name the PDF with the Report ID when we have one, so the file is
        # self-identifying even when moved out of its run folder.
        fname = f"report_{run_id}.pdf" if run_id else f"report_{tag}.pdf"
        out_pdf = os.path.join(PT.run_paths(out_dir).ensure().report, fname)
    with PdfPages(out_pdf) as pdf:
        for section in sections:
            try:
                section(ctx, pdf)
            except Exception as e:                       # one bad section must not kill the report
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=A4)
                fig.text(0.08, 0.9, f"[section '{section.__name__}' failed: {e}]",
                         fontsize=10, color="#B00020", wrap=True)
                _close(pdf, fig)
    return out_pdf


def compress_pdf(in_pdf: str, out_pdf: str | None = None, *, max_px: int = 850,
                 quality: int = 58, min_mb: float = 2.0, log=print) -> str | None:
    """Write a size-reduced COMPANION of a report PDF, for emailing/sharing.

    The bulk of a report is the embedded figure rasters; this downsamples each to
    `max_px` on its long edge and re-encodes it as JPEG (`quality`), while leaving
    the page TEXT vector (so formulas/labels stay crisp). The original `in_pdf` is
    never modified — a sibling `<name>_compressed.pdf` is written and its path
    returned. Returns None (no-op) when: PyMuPDF/Pillow are not installed (optional
    deps — `pip install 'mascope-peaky[compress]'`), the input is already under
    `min_mb`, or anything goes wrong. Deliberately kept out of `build()` so the
    primary report stays byte-for-byte deterministic (see test_determinism)."""
    if out_pdf is None:
        out_pdf = (in_pdf[:-4] if in_pdf.lower().endswith(".pdf") else in_pdf) + "_compressed.pdf"
    try:
        if os.path.getsize(in_pdf) < min_mb * 1e6:
            return None
    except OSError:
        return None
    try:
        import io
        import fitz                      # PyMuPDF (optional)
        from PIL import Image            # Pillow (optional)
    except Exception:
        log("[report] compress skipped (install 'mascope-peaky[compress]' for PyMuPDF+Pillow)")
        return None
    try:
        doc = fitz.open(in_pdf)
        seen: set = set()
        for page in doc:
            for img in page.get_images(full=True):
                xref = img[0]
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    raw = doc.extract_image(xref)
                    im = Image.open(io.BytesIO(raw["image"]))
                    w, h = im.size
                    if max(w, h) > max_px:
                        s = max_px / max(w, h)
                        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
                    page.replace_image(xref, stream=buf.getvalue())
                except Exception:
                    pass                  # one bad image must not abort compression
        doc.save(out_pdf, garbage=4, deflate=True, clean=True)
        doc.close()
        return out_pdf
    except Exception as e:                # never let compression break a run
        log(f"[report] compress failed ({e}); keeping the full report only")
        return None
