"""MS2 on the evidence scale: a source's MS2 facts (`peaky.ms2.levelfacts`) applied to its pair levels.

The rules: no grade 3a; an MS2 neutral loss gives 3b only per loss and channel where it
beats its own mass decoys, the row names the loss, an adduct loss never counts, used once; levels 1-3 build on 4a,
MS2 may establish the ion and the split, with precedence over MS1 5a / 5b; a fact lifts one rung only.

`apply` runs after the decision and the record (`source.level_source`), on the pair rows whose ION (element counts)
and ADDUCT an MS2 target ion matches; a row no fact matches is left exactly as it was. In order:

  1. precedence, never over a ceiling: a 5a held by a 5a ceiling (`ceilings`), or a 5b with one beneath its
     rejection (tag kind `decide.CEILING_UNDER_5B`), stands -- MS2 lifts a 5a only where a competitor was all that
     held it. Otherwise a 5a / 5b pair whose ion MS2 establishes -- the supported rival of its window's arbitration,
     having beaten every competitor the MS1 row still lists (a competitor the arbitration did not test leaves the
     5a / 5b standing, said in `ms2_precedence`) -- becomes 4b on a pinned split, 4c (the ion formula only) on an
     open one. Over a 5a (a competitor was all that held it) the
     row's MS1 split and positive facts stand: pinned with a fact it is 4a. Over a 5b (an MS1 check rejected the
     reading) only MS2 facts count from here, and the 5b reason fields move into `ms2_precedence` (the lifted row
     carries no reason field and no ceiling).
  2. the split: the reagent's RELEASE pins the split of a pair whose form adds a reagent group, and is a 4a
     fact (rung kind `RELEASE_KIND`, the scale's 4a fact list); a 4b or a 4c with its split open becomes 4a, a 4a
     gains the fact (an ion-only channel's 4c is never released).
  3. an MS2-made 4a takes the rungs the decision gives any 4a: 2c when the formula permits one structure
     (enumeration), else 3c when the universe names one compound for the formula (levels.naming's columns) and the list-rescue withholding
     does not withhold it (read as naming reads it: the withheld tag kind, or a lead a list rescued).
  4. the class loss: a 4a with a loss the facts carry (`levelfacts.LOSS_PAIRS`, above the run's own decoys)
     becomes 3b (rung kind `LOSS_KIND`); the loss is named in `ms2_loss`. Below 4a the loss waits (level 3 builds on
     4a: `would_lift` says so); at 3c or 2c it is recorded and lifts nothing.

levels.naming runs before, on the MS1 levels: a row MS2 moves takes naming's texts for its new level (`_naming_texts`:
rule_3c_why; an MS2-made 4a's 3c would-lift; an MS2-made 3c's universe tag and ' · universe: ' segment, and on 4b the
4a facts first in its would-lift).

No step writes 2a, 2b or 3a: no library match, diagnostic set or class source exists in the MS2 module.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import space as SP
from peaky.assignment.levels import universe as UV

__version__ = "0.4.7"  # 0.4.7: the level option label_alone_4b on the MS2 path: precedence over a 5a whose only 4a fact is the 15N label does not count the label (tag, evidence, a would-lift without it, and without the O line the labelled reagent brings where it was not counted); a release on a row the option held puts the label back; release_pairs / release_applies let the decision read the release first; 0.4.6: the competitors MS2 precedence must beat are the counted ones only (a not-counted segment of competitors_left names none, decide.counted_competitors_text); 0.4.5: the 3c routes read naming's CH2 series hold (naming.series_held, from the record column ch2_series); 0.4.4: the list-rescue withholding read as levels.naming reads it (a lead a list rescued); 0.4.3: a row MS2 moves takes levels.naming's texts for its new level; 0.4.2: the precedence 3c obeys tof_3c_base (naming's TOF rule); 0.4.1: NH4 tracking no longer a positive fact (_PF_KIND); 0.4.0: fact families: the release is a split fact ('split: MS2 ...'), fact_family, the family-aware level text; 0.3.0: level gradient: 4c below 4b; ion_only_why / fact_kind kept on every row it touches
# 0.2.0: no lift over a ceiling (5a in force, or beneath a 5b); the lifted row carries none
# 0.1.0: precedence over 5a / 5b, the release as the 4a fact, the loss as the 3b fact

RELEASE_KIND = DC.MS2_RELEASE_KIND
LOSS_KIND = DC.MS2_LOSS_KIND
#: the columns `apply` adds to every pair row ('' where no MS2 fact matches)
MS2_COLUMNS = ("ms2_facts", "ms2_loss", "ms2_precedence")
LIFT_3B = ("level 2 needs a library spectrum match (2a) or MS2 diagnostics that leave one structure (2b): "
           "not automatic")
#: an MS2-made 4a's would-lift after levels.naming's 3c segment (naming.would_lift_3c, or the list-rescue withholding's)
LIFT_3B_MS2 = "3b needs an MS2 neutral loss above its own mass decoys"
LIFT_4B_MS2 = DC.fact_list_text(DC.ORBI_4A_ION_FACTS, (*DC.ORBI_4A_SPLIT_FACTS, "the MS2 reagent release"))
#: ... on a row the level option label_alone_4b holds off 4a (the 15N label its only MS1 fact): the same facts without
#: the label, which counts only beside another fact
LIFT_4B_MS2_LABEL_ALONE = (DC.fact_list_text(DC.ORBI_4A_ION_FACTS, (*DC.ORBI_4A_SPLIT_FACTS[1:], "the MS2 reagent release"))
                           + DC.LABEL_ALONE_LIFT_TAIL)
#: ... where the row's O line the labelled reagent brings was not counted: the own-line fact names that exception
LIFT_4B_MS2_LABEL_ALONE_O = (DC.fact_list_text(DC.ORBI_4A_ION_FACTS_LABEL_ALONE_O,
                                               (*DC.ORBI_4A_SPLIT_FACTS[1:], "the MS2 reagent release"))
                             + DC.LABEL_ALONE_LIFT_TAIL)
LOSS_WAITS = "the MS2 neutral loss waits for 4a (level 3 builds on 4a)"
#: the MS1 positive-fact texts (decide.records) -> their 4a rung kinds (NH4 tracking is a tag since scale 0.12.1: no
#: positive fact, no rung kind)
_PF_KIND = (("15N label", "15N label"), ("own in-band isotope line", "own isotope line"),
            ("two routes co-vary", "route fact"), ("same neutral through the other reagent", "same-air fact"))


def read_facts(paths) -> pd.DataFrame | None:
    """The MS2 facts of one or more `ms2 analyze` folders (or `ms2_level_facts.csv` paths), stacked; None if none."""
    from peaky.ms2 import levelfacts as LF
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    frames = []
    for p in paths:
        p = os.path.expanduser(str(p))
        if os.path.isdir(p):
            p = os.path.join(p, LF.LEVEL_FACTS_FILE)
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    for c, t in LF.LEVEL_FACT_COLUMNS.items():
        if c not in df.columns:
            df[c] = ""
        if t == "bool":
            df[c] = df[c].astype(str).str.lower().eq("true")
        elif t == "float64":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[list(LF.LEVEL_FACT_COLUMNS)]


def _key(counts) -> frozenset:
    return frozenset((k, int(v)) for k, v in (counts or {}).items() if v)


def _ion_key(ion) -> frozenset:
    from peaky.ms2 import subformula as SF
    try:
        return _key(SF.parse_ion(str(ion))[0])
    except Exception:  # noqa: BLE001 -- an unreadable ion matches nothing
        return frozenset()


def _pair_key(neutral, adduct) -> frozenset:
    return _key(SP.ion_counts_of(neutral, adduct))


def _txt(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("nan", "<NA>") else str(v)


def _has_group(ion, adduct) -> bool:
    from peaky.ms2 import channels as CH
    try:
        return CH.ion_adduct(str(ion), str(adduct)).has_group
    except Exception:  # noqa: BLE001 -- a form the ion cannot be releases nothing
        return False


def _gather(facts: pd.DataFrame) -> dict:
    """{(ion key, adduct): merged fact} over every target-ion row of the facts (windows of one ion pooled)."""
    out: dict = {}
    for f in facts.itertuples():
        k = (_ion_key(f.ion), str(f.adduct))
        g = out.setdefault(k, dict(ion=str(f.ion), est=False, beaten=set(), ion_how="", ion_note="", release=False,
                                   release_how="", loss="", loss_text="", loss_how="", loss_note=""))
        if bool(f.ion_established) and not g["est"]:
            g["est"], g["ion_how"] = True, _txt(f.ion_how)
        if bool(f.ion_established):
            g["beaten"] |= {_ion_key(x) for x in _txt(f.beaten_rivals).split("|") if x}
        elif _txt(f.ion_how) and not g["ion_note"]:
            g["ion_note"] = _txt(f.ion_how)
        if bool(f.release) and _has_group(f.ion, f.adduct) and not g["release"]:
            g["release"], g["release_how"] = True, _txt(f.release_how)
        if _txt(f.loss) and not g["loss"]:
            g["loss"], g["loss_text"], g["loss_how"] = _txt(f.loss), _txt(f.loss_text), _txt(f.loss_how)
        elif _txt(f.loss_how) and not g["loss_note"]:
            g["loss_note"] = _txt(f.loss_how)
    return out


def release_pairs(facts: pd.DataFrame | None) -> set:
    """The (ion key, adduct) of every target ion whose facts carry the reagent's release (`_gather`: a form that adds
    a reagent group) -- what `release_applies` reads; empty without facts."""
    if facts is None or not len(facts):
        return set()
    return {k for k, g in _gather(facts).items() if g["release"]}


def release_applies(rel: set, neutral, adduct, ion_only_reading=False) -> bool:
    """`apply` would read the reagent's release as a 4a fact of the pair (``rel``: `release_pairs`): its ion and
    adduct match a released target ion and the channel is not ion-only. The decision reads it under the level option
    label_alone_4b (another 4a fact beside the 15N label: the pair reads as with the option off)."""
    a = str(adduct)
    return bool(rel) and (_pair_key(neutral, a), a) in rel and a not in SP.ION_ONLY and not DC._b(ion_only_reading)


def _rungs(text) -> list:
    out = []
    for part in _txt(text).split(" | "):
        rung, sep, kinds = part.partition(": ")
        if sep:
            out.append((rung, {k.strip() for k in kinds.split(",") if k.strip()}))
    return out


def _rung_text(rungs) -> str:
    return " | ".join(f"{rg}: " + ", ".join(sorted(kk)) for rg, kk in rungs)


def _pf_kinds(pf) -> set:
    kinds = set()
    for seg in _txt(pf).split("; "):
        seg = SC.strip_family(seg)
        for head, kind in _PF_KIND:
            if seg.startswith(head):
                kinds.add(kind)
    return kinds


def _label_alone_of_record(neutral, adduct, pf) -> bool:
    """`apply`'s reading without ``label_alone`` (a record levelled without it): the pair's only 4a fact in its
    positive fact is the 15N label -- the label, and at most own in-band isotope lines that are all O lines of an
    adduct whose reagent brings O to the ion (decide.reagent_brings_o), as the decision reads it under the level
    option label_alone_4b."""
    kinds = _pf_kinds(pf)
    if "15N label" not in kinds or kinds - {"15N label", "own isotope line"}:
        return False
    if "own isotope line" not in kinds:
        return True
    if not DC.reagent_brings_o(neutral, adduct):
        return False
    for seg in _txt(pf).split("; "):
        seg = SC.strip_family(seg)
        if seg.startswith("own in-band isotope line"):
            m = re.search(r"\(([^()]*) of the neutral\)\s*$", seg)
            if not m or {x.strip() for x in m.group(1).split(",") if x.strip()} != {"O"}:
                return False
    return True


def _competitor_keys(left) -> list:
    """The counted competitors of a `competitors_left` text: [(name, pair key)]; a not-counted segment names none."""
    out = []
    for name in DC.counted_competitors_text(_txt(left)).split("; "):
        n, _sp, a = name.strip().partition(" ")
        if n and a:
            out.append((name.strip(), _pair_key(n, a)))
    return out


def _names_3c(r, opts: dict | None = None) -> bool:
    """The universe names one compound for the row's formula (levels.naming columns: universe_lift and
    universe_evaluable), and the list-rescue withholding does not hold it back -- read as levels.naming reads it (naming._withheld: the
    withheld tag kind, or a lead a list rescued), so every 3c route applies the guard alike; nor does the CH2 series
    hold (naming.series_held: the row's ch2_series chain fact and the level option series_name_hold given here)."""
    from peaky.assignment.levels import naming as NM
    return (DC._b(r.get("universe_lift", False)) and DC._b(r.get("universe_evaluable", False))
            and not NM._withheld(r) and not NM.series_held(r, opts))


def _naming_texts(out, i, r, L: str, pinned: bool, uv, opts: dict | None = None) -> None:
    """levels.naming's texts for the level MS2 gave row ``i`` (naming ran on its MS1 level, ``r``): its
    rule_3c_why; on an MS2-made 4a the would-lift's 3c segment; on an MS2-made 3c the universe tag (the tags the rule
    makes untrue on a 3c go, as naming drops them) and the ' · universe: ' segment."""
    from peaky.assignment.levels import naming as NM
    if not (pinned and L in ("4a", "4b", "3c")):
        out.at[i, "rule_3c_why"] = NM.why_unpinned(L)
        return
    h = uv.hit(str(r["neutral_formula"])) if uv is not None else None
    lift = bool(h is not None and h.evaluable and h.lift)
    wh = NM._withheld(r)
    held = NM.series_held(r, opts) if (lift and not wh and L != "3c") else 0      # the CH2 series hold
    why = (h.why() if lift and L == "3c" else NM.WITHHELD_WHY if lift and wh else
           NM.series_hold_why(h, held) if held else
           NM.TOF_3C_NEEDS_FACT_TAG if lift and L == "4b" else NM.why_not_lifted(h, uv is not None))
    out.at[i, "rule_3c_why"] = why
    if L == "4a":
        seg = (DC.LIFT_3C_WITHHELD if (lift and wh) else NM.series_hold_seg(h, held) if held else
               NM.would_lift_3c(h, uv is not None))
        out.at[i, "would_lift"] = seg + "; " + _txt(out.at[i, "would_lift"])
    elif L == "3c":
        drop = NM._LEGACY_TAG_PREFIXES + (DC.UNCITED_TAG,)
        tags = [t for t in NM._split_tags(r.get("tags", "")) if not t.startswith(drop)
                and not t.startswith("universe: ") and t != NM.TOF_3C_NEEDS_FACT_TAG]
        kinds = {k for k in _txt(out.at[i, "tag_kinds"]).split("|") if k} - set(NM._LEGACY_TAG_KINDS) - {
            DC.UNCITED_KIND, NM.TOF_3C_NEEDS_FACT_KIND, NM.UNIVERSE_TAG_KIND}
        if h is not None:
            tags.append(NM._universe_tag(h, "3c", NM.version_of(uv)))
            kinds.add(NM.UNIVERSE_TAG_KIND)
        out.at[i, "tags"] = " | ".join(tags)
        out.at[i, "tag_kinds"] = "|".join(sorted(kinds))
        out.at[i, "evidence"] = _txt(out.at[i, "evidence"]) + f" · universe: {why}"


def apply(levels: pd.DataFrame, facts: pd.DataFrame | None, *, tof: bool | None = None,
          opts: dict | None = None, uv=UV.UNSET, label_alone: set | None = None) -> pd.DataFrame:
    """The pair levels with the MS2 facts applied (module docstring) and the `MS2_COLUMNS` added. ``tof`` (None:
    read per row off its ``test_set``) and the level options ``opts`` give the precedence path naming's base rule:
    on a TOF under ``tof_3c_base = 4a`` a 3c needs a positive fact, so a lifted row without one stays at 4b. ``uv``:
    the universe the rows were named with (None: none installed; unset: the configured one), whose texts a row MS2
    moves takes (`_naming_texts`). ``label_alone``: the pairs whose only 4a fact is the 15N label under the level option label_alone_4b
    (`decide.label_alone_pairs`; None: read off a row's positive fact, `_label_alone_of_record`: the label its only kind
    beside own lines that are all O lines the labelled reagent brings, the same rule): with the option on,
    precedence over such a 5a does not count the label (the row reads as the MS1 decision would read it), and a
    reagent release that lifts a row the option held at 4b puts the label back among its facts."""
    from peaky.assignment.levels import naming as NM
    tof_base_4a = NM.options(opts)["tof_3c_base"] == "4a"
    lab_on = NM.label_alone_4b(opts)
    out = levels.copy()
    for c in MS2_COLUMNS:
        out[c] = ""
    if facts is None or not len(facts) or not len(out):
        return out
    by = _gather(facts)
    cols = list(out.columns)
    uvs = [] if uv is UV.UNSET else [uv]

    def _uv():
        if not uvs:
            uvs.append(UV.configured(out["neutral_formula"].astype(str)))
        return uvs[0]
    for i in out.index:
        r = out.loc[i]
        n, a = str(r["neutral_formula"]), str(r["adduct"])
        g = by.get((_pair_key(n, a), a))
        if g is None:
            continue
        L0 = _txt(r["evidence_level"])
        facts_txt = "; ".join(x for x in (g["ion_how"] or g["ion_note"], g["release_how"],
                                          g["loss_how"] or g["loss_note"]) if x)
        out.at[i, "ms2_facts"] = facts_txt
        if g["loss"]:
            out.at[i, "ms2_loss"] = g["loss_text"]
        if L0 in ("reagent", "NA", ""):
            continue
        L, prec, ms1_ok = L0, "", True
        kinds4 = next((kk for rg, kk in _rungs(r.get("rung_facts", "")) if rg == "4a"), set())
        pinned = bool(DC._b(r.get("split_pinned", False)))
        tagk = set(x for x in _txt(r.get("tag_kinds", "")).split("|") if x)
        ion_only = a in SP.ION_ONLY or DC._b(r.get("ion_only_reading", False))
        rel_ok = bool(g["release"]) and not ion_only
        la_row, la_o_lines = False, ""      # label_alone_4b on: precedence does not count the label (below)
        # 1. precedence over 5a / 5b -- never over a ceiling: a 5a ceiling in force (`ceilings`), or one beneath a
        # 5b's rejection (tag kind decide.CEILING_UNDER_5B), is no competitor an arbitration can beat
        held = (_txt(r.get("ceilings", "")).split("|") if L0 == "5a" else
                [k[len(DC.CEILING_UNDER_5B):] for k in sorted(tagk) if k.startswith(DC.CEILING_UNDER_5B)])
        held = [x for x in held if x]
        if L0 in ("5a", "5b") and g["est"] and held:
            prec = (f"MS1 5a held by a ceiling ({'|'.join(held)}) -- MS2 lifts a 5a only where a competitor was all "
                    "that held it" if L0 == "5a" else
                    f"MS1 5b held by a ceiling beneath its rejection ({'|'.join(held)}) -- the ceiling would hold "
                    "without the rejection")
        elif L0 in ("5a", "5b") and g["est"]:
            comps = _competitor_keys(r.get("competitors_left", ""))
            untested = [nm for nm, k in comps if k not in g["beaten"]]
            if untested:
                prec = (f"MS2 arbitration supported the ion; competitor(s) not tested by the arbitration: "
                        f"{'; '.join(untested)} -- MS1 {L0} stands")
            else:
                why = "; ".join(x for x in (_txt(r.get("rejected_by", "")), _txt(r.get("rejected_note", "")),
                                            _txt(r.get("untested", "")), _txt(r.get("untested_why", ""))) if x)
                prec = f"MS2 over MS1 {L0}: {g['ion_how']}" + (f" [MS1 {L0} reasons: {why}]" if why else "")
                L = "4b" if pinned else "4c"
                tagk.add("MS2 precedence")
                if L0 == "5b":
                    L = "4c"
                    # the MS1 5b reasons no longer hold on the lifted row, nor a ceiling a legacy row still carries
                    # (a lifted 5a carried none: the guard above)
                    ms1_ok, pinned = False, False
                    for c in ("rejected_by", "rejected_note", "untested", "untested_why", "ceilings"):
                        if c in cols:
                            out.at[i, c] = ""
                else:
                    kinds4 = _pf_kinds(r.get("positive_fact", ""))
                    if (lab_on and pinned and "15N label" in kinds4 and not rel_ok
                            and ((n, a) in label_alone if label_alone is not None
                                 else _label_alone_of_record(n, a, r.get("positive_fact", "")))):
                        # level option label_alone_4b: the label is the pair's only 4a fact (an O line the labelled
                        # reagent brings is none) -- it pins the split, it does not lift the row; a release (another
                        # 4a fact) would leave the reading as with the option off
                        la_row = True
                        m = re.search(r"own in-band isotope line\(s\) (\S+) \(", _txt(r.get("positive_fact", "")))
                        # the not-counted text names the O line(s) only (decide.reagent_o_lines)
                        la_o_lines = (DC.reagent_o_lines(m.group(1)) or m.group(1)) if (
                            m and "own isotope line" in kinds4) else ""
                        kinds4 = set()
                        tagk |= {DC.LABEL_ALONE_KIND} | ({DC.LABEL_ALONE_O_KIND} if la_o_lines else set())
                    if pinned and kinds4:
                        L = "4a"
                    elif pinned and _names_3c(r, opts):
                        # MS2 precedence onto a pinned split whose formula names one compound --
                        # on 4b, so not on a TOF under tof_3c_base = 4a (naming's rule: 3c there needs a fact)
                        row_tof = str(r.get("test_set", "")).startswith("tof") if tof is None else bool(tof)
                        if not (row_tof and tof_base_4a):
                            L = "3c"
        out.at[i, "ms2_precedence"] = prec
        if L == L0 and L0 in ("5a", "5b"):
            if g["loss"]:
                out.at[i, "would_lift"] = _txt(r["would_lift"]) + "; " + LOSS_WAITS
            out.at[i, "evidence"] = _txt(r["evidence"]) + " · MS2: " + facts_txt
            continue
        # 2. the reagent's release pins the split and is a 4a fact
        made4a = False
        pf_add = ""
        restore = False         # a row label_alone_4b held at 4b: the release is another 4a fact, the label counts
        if rel_ok:
            pf_add = DC.with_family(SC.FAMILY_SPLIT, f"MS2 {g['release_how']}")
            if L in ("4b", "4c"):
                kinds4 = ({RELEASE_KIND} | (_pf_kinds(r.get("positive_fact", "")) if ms1_ok else set()))
                L, made4a, pinned = "4a", True, True
            elif L in ("4a", "3c", "2c"):
                kinds4 = kinds4 | {RELEASE_KIND}
            if ms1_ok and DC.LABEL_ALONE_KIND in tagk and L in ("4a", "3c"):
                # (source.level_source gives the decision the release first, so it never holds such a row; this
                # reads a record levelled without it: the label is a fact again, the tag goes)
                restore = True
                kinds4 = kinds4 | {"15N label"}
                tagk -= {DC.LABEL_ALONE_KIND, DC.LABEL_ALONE_O_KIND}
            tagk.add("MS2 reagent release")
        if L == "4a" and L0 not in ("4a",):
            made4a = True
        # 3. the rungs of an MS2-made 4a (a 3c on 4b -- no positive fact -- has the single rung 3c)
        rungs = [("4a", kinds4)] if (L in ("4a", "2c") or (L == "3c" and kinds4)) else []
        if L0 in ("3c", "2c"):
            rungs += [(rg, kk) for rg, kk in _rungs(r.get("rung_facts", "")) if rg != "4a"]
        elif L == "3c":
            rungs.append(("3c", {DC.RUNG_3C_KIND}))
        if made4a and L == "4a":
            if DC.single_structure(n):
                L = "2c"
                rungs.append(("2c", {"enumeration"}))
            elif _names_3c(r, opts):
                # the universe names one compound for the formula (universe_lift, evaluable)
                L = "3c"
                rungs.append(("3c", {DC.RUNG_3C_KIND}))
        # 4. the class loss
        if g["loss"]:
            tagk.add("MS2 neutral loss")
            if L == "4a":
                L = "3b"
                rungs.append(("3b", {LOSS_KIND}))
        if rungs and not DC.chain_ok(L, rungs):
            raise AssertionError(f"{n} {a} at {L}: a fact lifts two rungs, a rung has no fact, or the rungs form "
                                 f"no chain of the level ({rungs})")
        if L not in SC.LEVELS:
            raise AssertionError(f"level {L!r} of {n} {a} is no emitted code of the scale (scale.LEVELS)")
        # the record
        out.at[i, "rung_facts"] = _rung_text(rungs)
        out.at[i, "tag_kinds"] = "|".join(sorted(tagk))
        ev_ms1 = _txt(r["evidence"])
        if pf_add:
            pf = _txt(r.get("positive_fact", "")) if ms1_ok else ""
            if restore:
                lab = DC.with_family(SC.FAMILY_SPLIT, "15N label")
                pf = "; ".join(x for x in (lab, pf) if x)
                drop = (DC.LABEL_ALONE_TAG, DC.LABEL_ALONE_O_TAG)
                out.at[i, "tags"] = " | ".join(t for t in _txt(r.get("tags", "")).split(" | ") if t and t not in drop)
                # the MS1 evidence as the decision writes a labelled row: the label its positive fact, no such tag
                ev_ms1 = re.sub(r" · positive fact: none \(15N label alone: [^·]*?\) · ", f" · positive fact: {lab} · ",
                                ev_ms1)
                for t in drop:
                    ev_ms1 = ev_ms1.replace(" | " + t, "").replace(t + " | ", "").replace(" · tags: " + t,
                                                                                          " · tags: none")
            out.at[i, "positive_fact"] = "; ".join(x for x in (pf, pf_add) if x)
        elif la_row and "positive_fact" in cols:
            out.at[i, "positive_fact"] = ""
        if "split_pinned" in cols:
            out.at[i, "split_pinned"] = pinned
        if g["release"] and pinned and "split_how" in cols and RELEASE_KIND not in _txt(r.get("split_how", "")):
            out.at[i, "split_how"] = _txt(r.get("split_how", "")) + f"; pinned by the {RELEASE_KIND}"
        pf_now = out.at[i, "positive_fact"] if "positive_fact" in cols else ""
        on4a = bool(rungs) and rungs[0][0] == "4a"
        fam = DC.fact_family_cell(L, pf_now, kinds4) if (on4a or L not in ("3c",)) else ""
        fam0 = _txt(r.get("fact_family", ""))
        base0 = _txt(r.get("rung_base", "")) or ("4a" if kinds4 and L0 in ("4a", "3c", "2c") else
                                                  ("4b" if L0 == "3c" else ""))
        base = "4a" if on4a else ("4b" if L == "3c" else "")
        if "rung_base" in cols:
            out.at[i, "rung_base"] = base
        if L != L0:
            out.at[i, "evidence_level"] = L
            # a label-alone row (label_alone_4b on) says why the label did not lift it
            la_txt = ((" · positive fact: " + (DC.LABEL_ALONE_FACT_O.format(lines=la_o_lines) if la_o_lines
                                                else DC.LABEL_ALONE_FACT)) if la_row else "")
            out.at[i, "evidence"] = (f"{SC.level_text(L, fam, base)}{la_txt} · MS2: {facts_txt} · MS1 {L0}: "
                                     f"{ev_ms1}")
            # a 3c on 4b (MS2 precedence, no positive fact) names the 4a facts first, as levels.naming's 3c on 4b;
            # a label-alone row's are the facts without the label
            l4b = ((LIFT_4B_MS2_LABEL_ALONE_O if la_o_lines else LIFT_4B_MS2_LABEL_ALONE) if la_row
                   else LIFT_4B_MS2)
            l3c = "level 2 (MS2 / standards) is not automatic" if base == "4a" else NM.lift_3c_on_4b(l4b)
            out.at[i, "would_lift"] = {"3b": LIFT_3B, "4a": LIFT_3B_MS2, "4b": l4b, "4c": l4b,
                                       "2c": SC.LIFT_LEVEL_1, "3c": l3c}[L]
            if L in ("4b", "4c") and g["loss"]:
                out.at[i, "would_lift"] += "; " + LOSS_WAITS
            if L in SC.FAMILY_LEVELS and fam == SC.FAMILY_ION:
                out.at[i, "would_lift"] += "; " + DC.LIFT_SPLIT_FACT
            if "rule_3c_why" in cols:
                # levels.naming ran on the MS1 level: its texts for the level MS2 gave
                _naming_texts(out, i, r, L, pinned, _uv(), opts)
            if la_row:
                tt = [t for t in _txt(out.at[i, "tags"] if "tags" in cols else "").split(" | ") if t]
                tt += [DC.LABEL_ALONE_TAG] + ([DC.LABEL_ALONE_O_TAG] if la_o_lines else [])
                out.at[i, "tags"] = " | ".join(tt)
        else:
            ev0 = ev_ms1
            if L in SC.FAMILY_LEVELS and (fam != fam0 or base != base0):
                # the release joined the facts (a split fact): the opening level text reads the new family (a 3c on
                # 4b moves onto 4a)
                old = SC.level_text(L, fam0, base0)
                if ev0.startswith(old):
                    ev0 = SC.level_text(L, fam, base) + ev0[len(old):]
                elif " · " in ev0:
                    ev0 = SC.level_text(L, fam, base) + " · " + ev0.split(" · ", 1)[1]
                if SC.FAMILY_SPLIT in fam.split("|"):
                    out.at[i, "would_lift"] = _txt(r["would_lift"]).replace("; " + DC.LIFT_SPLIT_FACT, "")
                if L == "3c" and base == "4a" and base0 == "4b":
                    # on 4a now: the 4a facts naming's 3c on 4b named are no longer what lifts it
                    out.at[i, "would_lift"] = "level 2 (MS2 / standards) is not automatic"
            out.at[i, "evidence"] = ev0 + " · MS2: " + facts_txt
            if L in ("4b", "4c") and g["loss"]:
                out.at[i, "would_lift"] = _txt(out.at[i, "would_lift"]) + "; " + LOSS_WAITS
        # why a 4c reads the ion only; the kinds of the facts behind a rung at 4a or above
        if L == "4c" and (L0 != "4c" or not _txt(r.get("ion_only_why", ""))):
            split_txt = ("the MS1 split does not count over an MS1 5b (MS2 precedence)" if L0 == "5b"
                         else _txt(r.get("split_how", "")))
            out.at[i, "ion_only_why"] = DC.ion_only_why("4c", ion_only=ion_only, adduct=a,
                                                        ion_only_reading=r.get("ion_only_reading", False),
                                                        split_how=split_txt)
        elif L != "4c":
            out.at[i, "ion_only_why"] = ""
        out.at[i, "fact_kind"] = DC.fact_kind_cell(L, pf_now, kinds4)
        out.at[i, "fact_family"] = fam
        if "claim" in cols:
            out.at[i, "claim"] = SC.claim_class(L)
    return out
