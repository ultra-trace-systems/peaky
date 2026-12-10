"""Step 2 of the evidence scale: is the neutral / adduct split of the ion pinned?

The committed ion is decomposed over the run's adducts (the profile's, every
non-ion-only adduct the run committed, [M+NH4]+ beside [M+H]+, and the pair's
own adduct) minus the LOCKED side channels; each decomposition's neutral is
tested for plausibility (`space.Space.plausible_neutral`). The split is pinned
when the ion carries the labelled reagent atom on the labelled channel (the 15N
label), or the committed reading is the only plausible decomposition; it is
open otherwise. Rule order (the first that decides wins):

  no ion composition -> open | ion-only channel -> open | the label -> PINNED (never
  when the committed neutral carries ^N itself, G2: the rules below then decide) |
  ^N on an unlabelled adduct -> open | the PAm N-free rule (PAm profile only: an
  N-free neutral read as [M+H]+ -> open; PAM_NFREE_RULE) | the amine gate (positive runs with
  [M+NH4]+ in the grid) | only decomposition -> PINNED | halogen count -> PINNED
  (as coded it is subsumed by "only decomposition") | committed neutral not
  plausible -> open | level option cluster_partner (off by default): a urea-profile cluster open only
  against its covalent X+urea [M+H]+ reading -> a CANDIDATE (split left open here; decide.inpass pins it after
  the internal pass where nothing else holds the row, levels.clusterpartner) | k decompositions -> open.

THE AMINE GATE. On a run where [M+NH4]+ is the reagent's own channel it stays in
the grid and the engine's amine gate decides each NH4 reading (Si -> kept;
protected identity -> kept; tracks its own [M+H]+ / urea parent -> kept, the
split OPEN: tracking is a tag only, it pins nothing and is no positive fact (NH4
tracking check against reference identifications); else re-read as the amine unless that amine is
valence-impossible). The NH4 ADMISSIBILITY RULE: for a committed [M+H]+, an NH4
reading Y [M+NH4]+ whose Y has no uronium adduct ION in the run (by composition,
under any reading, in any ledger) while one of them lies in the scan leaves the
set before the gate. On the PAm profile Y's parents are its [M+H]+ and its
propylaminium cluster (`PARENTS_BY_PROFILE`), and the texts say "propylaminium".

THE PAm REAGENT. X [M+C3H7NH3]+ and X+C3H9N [M+H]+ are the same ion: both are in
the grid, and the X+propylamine isobar is admitted over the context window like
the urea one (`REAGENT_MOLS_BY_PROFILE`). The reagent's own ions never reach the
split (decide's PAm reagent bucket).

THE CONTEXT WINDOW. A reading excluded only by the context window still counts
(the split OPENS) when it is the X+reagent isobar of the committed cluster; any
other window-only exclusion keeps a pin and is disclosed.

SIDE CHANNELS are locked by default (`evidence.SIDE_CHANNELS_LOCKED`,
`evidence.UNLOCKED`): formate, acetate, CO3-, O2-, O3-, NH4+ (except the
uronium run's own channel), Na+ and chloride never enter the grid; where one
would open a pinned split the split text says so.

Each split returns its gate facts (`gi`) with it: no global state.
"""
from __future__ import annotations

import re

import numpy as np

from peaky.assignment.levels import clusterpartner as CPT
from peaky.assignment.levels import space as SP
from peaky.chem import chemistry as C

# the as-built side channels (the unlocked split's extra grid; the as-built note's names)
SIDE = {"negative": ["[M+CHO2]-", "[M+C2H3O2]-", "[M+CO3]-", "[M+O2]-", "[M+NO3]-"],
        "positive": ["[M+NH4]+", "[M+Na]+"]}
SIDE_NAME = {"[M+CHO2]-": "formate", "[M+C2H3O2]-": "acetate", "[M+CO3]-": "CO3-", "[M+O2]-": "O2-",
             "[M+NO3]-": "14N nitrate", "[M+NH4]+": "NH4+", "[M+Na]+": "Na+"}
# every side channel the scale locks (adduct -> channel name); [M+O3]- has no adduct composition in the code base
SIDE_CHANNEL_NAMES = {"[M+CHO2]-": "formate", "[M+C2H3O2]-": "acetate", "[M+CO3]-": "CO3-", "[M+O2]-": "O2-",
                      "[M+O3]-": "O3-", "[M+NH4]+": "NH4+", "[M+^NH4]+": "NH4+", "[M+Na]+": "Na+"}
# [M+NH4]+ on a positive run is the reagent's own channel there (decided by the amine gate), not a side channel.
# Keyed by POLARITY, not by the reagent profile (as built; see BACKLOG).
OWN_REAGENT_CHANNEL = {"positive": {"[M+NH4]+"}}
# chloride: a side channel no run scored; locked like formate, named where it would open a pinned split (a re-run
# of the split with it). Its lock only blocks an ADDITION: a grid that already holds [M+Cl]- keeps it (as built).
V1_SIDE_EXTRA = {"negative": {"[M+Cl]-": "chloride"}}
# the X+reagent isobar's reagent molecules (keyed by polarity, as built; the PAm profile's keyed by the profile)
REAGENT_MOLS = {"positive": {"urea": {"C": 1, "H": 4, "N": 2, "O": 1}},
                "negative": {"HNO3": {"H": 1, "N": 1, "O": 3}, "H^NO3": {"H": 1, "^N": 1, "O": 3},
                             "HBr": {"H": 1, "Br": 1}}}
PAM_PROFILE = "PAm"
PAM_CLUSTER = "[M+C3H7NH3]+"
REAGENT_MOLS_BY_PROFILE = {PAM_PROFILE: {"propylamine": {"C": 3, "H": 9, "N": 1}}}
URONIUM_PARENTS = ("[M+H]+", "[M+(CH4N2O)H]+")
# the NH4 admissibility rule's parents of Y (the reagent's adduct ions) and the word they print under, per profile
PARENTS_BY_PROFILE = {PAM_PROFILE: ("[M+H]+", PAM_CLUSTER)}
PARENT_WORD_BY_PROFILE = {PAM_PROFILE: "propylaminium"}
PARENT_WORD_DEFAULT = "uronium"
# THE PAm N-FREE RULE (a declared chemistry rule): propylaminium protonates only bases
# stronger than propylamine, so an N-free neutral read as [M+H]+ on the PAm profile cannot have taken the proton from
# the reagent ion -- its split stays OPEN whatever else the grid says (4c 'ion only'). No PAm truth set stands behind
# it; it is the chemistry declared, applied on the PAm profile only, to the committed [M+H]+ reading only.
PAM_NFREE_HOW = "an N-free neutral cannot take a proton from propylaminium"
PAM_NFREE_RULE = ("declared chemistry rule (PAm only): an N-free neutral read as [M+H]+ keeps its split open; "
                  "propylaminium protonates only bases stronger than propylamine; no PAm truth set behind it")
AMINE_R_MIN = 0.6            # assign_batch.run(amine_r_min=0.6): the run's own value when it recorded one
AMINE_R_REJECT = 0.2         # cleanup.prefer_amine_over_ammonium's default
AMINE_MIN_OVERLAP = 12       # cleanup.prefer_amine_over_ammonium's default (2-h bins)
GATE_WHY = {"reject": "independent time trace", "ambiguous": "only weak tracking",
            "presence-cap": "parent flat, adduct unconfirmable", "presence-reread": "parent channels absent",
            "presence-keep": "no time series to confirm"}
NO_TS_WHY = "no time series: nothing can be confirmed"
_PARENT_LABEL = {"[M+H]+": "[M+H]+", "[M+(CH4N2O)H]+": "urea cluster", PAM_CLUSTER: "propylaminium cluster"}


def profile_name(ctx) -> str:
    """A run context's reagent profile name (its level space's `space.Space.prof`); '' when it has none."""
    prof = getattr(getattr(ctx, "space", None), "prof", None)
    return str(getattr(prof, "name", "") or "")


def profile_of(S) -> str:
    """The source's reagent profile name (`profile_name` of its context)."""
    return profile_name(getattr(S, "ctx", None))


def is_locked(channel_name: str) -> bool:
    """A side channel is locked unless the single switch is off or it is in evidence.UNLOCKED."""
    from peaky.assignment import evidence as EV
    return bool(EV.SIDE_CHANNELS_LOCKED) and channel_name not in EV.UNLOCKED


def locked_adducts() -> set:
    return {a for a, nm in SIDE_CHANNEL_NAMES.items() if is_locked(nm)}


def _b(v) -> bool:
    from peaky.assignment import evidence as EV
    return bool(EV.truthy(v)) if not isinstance(v, (bool, np.bool_)) else bool(v)


# ---------------------------------------------------------------------------
# the amine gate
# ---------------------------------------------------------------------------
def _ion_key(ic):
    return tuple(sorted((k, int(v)) for k, v in (ic or {}).items() if v))


def _canon(f):
    try:
        return C.format_formula({k: v for k, v in C.parse_formula(str(f)).items() if v})
    except Exception:  # noqa: BLE001
        return str(f)


def _mz(Y, ad):
    try:
        return float(C.ion_mz(Y, ad))
    except Exception:  # noqa: BLE001
        return float("nan")


def _where(reading, srcs):
    """'C9H20N2O [M+H]+ (merged, 1 per-file)' for the NH4 admissibility rule's ion index."""
    nm = "merged" in srcs
    npf = len([x for x in srcs if x != "merged"])
    w = ", ".join(x for x in (("merged" if nm else ""), (f"{npf} per-file" if npf else "")) if x)
    return f"{reading} ({w})"


class AmineGate:
    """The engine's amine gate (`cleanup.prefer_amine_over_ammonium`'s order)
    as a decision on one neutral X read as [M+NH4]+, plus the NH4 admissibility
    rule's ion index. ``ledger`` = the merged ledger (a source's pair table on a
    one-file source); ``ts_peaks`` = the batch time series (None: the presence
    path); ``protected`` = the neutrals the gate never re-reads; ``scan`` =
    (first, last) m/z of the run's peaks; ``per_file`` = {sid: ledger} (their
    M0 rows join the ion index); ``nh4_main`` = [M+NH4]+ is the run's own reagent adduct
    (the engine's `nh4_main`); ``profile`` = the reagent profile name: its
    parents of Y (`PARENTS_BY_PROFILE`, the uronium parents otherwise) and the
    word the rule prints them under (`word`)."""

    def __init__(self, ledger, ts_peaks, protected, scan=None, per_file=None, *, r_min: float = AMINE_R_MIN,
                 nh4_main: bool = False, profile: str = ""):
        from peaky.assignment import cleanup as CU
        self.parent_adducts = PARENTS_BY_PROFILE.get(profile, URONIUM_PARENTS)
        self.word = PARENT_WORD_BY_PROFILE.get(profile, PARENT_WORD_DEFAULT)
        vkw = {} if self.parent_adducts == URONIUM_PARENTS else dict(parents=self.parent_adducts)
        self.verdict = CU._covariation_verdict(ledger, ts_peaks, r_min, AMINE_R_REJECT, AMINE_MIN_OVERLAP, **vkw)
        self.protected = set(protected)
        self.nh4_main = bool(nh4_main)          # [M+NH4]+ is the reagent's own adduct (an NH4+ run)
        self.has_ts = ts_peaks is not None
        self.memo: dict = {}
        self.parents = {ad: {_canon(z) for z in ledger.loc[ledger["adduct"] == ad, "neutral_formula"].dropna().astype(str)}
                        for ad in self.parent_adducts}
        self.ions: dict = {}
        for src, led in [("merged", ledger)] + sorted((per_file or {}).items()):
            L = led
            if "role" in L.columns and src != "merged":
                L = L[L["role"].astype(str) == "M0"]
            sub = L[["neutral_formula", "adduct"]].dropna().astype(str).drop_duplicates()
            for nf, ad in zip(sub["neutral_formula"], sub["adduct"]):
                ic = SP.ion_counts_of(nf, ad)
                if ic:
                    self.ions.setdefault(_ion_key(ic), {}).setdefault(f"{nf} {ad}", set()).add(src)
        self.scan = scan
        self.adm_memo: dict = {}

    def nh4_admissibility(self, Y) -> dict:
        """The NH4 admissibility rule: dict(ok, why, present, testable, own_name).
        ok False = no reagent adduct ion of Y (`parent_adducts`) in the run although one lies in the scan."""
        if Y in self.adm_memo:
            return self.adm_memo[Y]
        present, testable, offscan = [], [], []
        for ad in self.parent_adducts:
            hits = self.ions.get(_ion_key(SP.ion_counts_of(Y, ad)), {})
            if hits:
                present.append((ad, [_where(rd, srcs) for rd, srcs in sorted(hits.items())]))
            mz = _mz(Y, ad)
            inside = self.scan is None or (np.isfinite(mz) and self.scan[0] <= mz <= self.scan[1])
            (testable if inside else offscan).append((ad, mz))
        lab = _PARENT_LABEL
        wd = self.word
        if present:
            g = dict(ok=True, why=f"{wd} adduct ion present: " + "; ".join(
                f"{lab[a]} m/z {_mz(Y, a):.4f} as {' / '.join(h)}" for a, h in present))
        elif not testable:
            g = dict(ok=True, why=f"both {wd} adducts of Y lie outside the scan (" + ", ".join(
                f"{lab[a]} m/z {m:.2f}" for a, m in offscan) + "): alias stays admissible")
        else:
            g = dict(ok=False, why=f"no {wd} adduct ion of Y present (merged + per-file ledgers): " + ", ".join(
                f"{lab[a]} m/z {m:.2f} in scan, absent" for a, m in testable) + "".join(
                f", {lab[a]} m/z {m:.2f} outside the scan (not counted)" for a, m in offscan))
        g.update(present=[a for a, _h in present], testable=[a for a, _ in testable],
                 own_name=any(_canon(Y) in self.parents[a] for a, _h in present))
        self.adm_memo[Y] = g
        return g

    def _parents_txt(self) -> str:
        """'[M+H]+/urea' (the uronium parents, as built); '[M+H]+/propylaminium cluster' on PAm."""
        if self.parent_adducts == URONIUM_PARENTS:
            return "[M+H]+/urea"
        return "/".join(_PARENT_LABEL.get(a, a) for a in self.parent_adducts)

    def __call__(self, X) -> dict:
        if X in self.memo:
            return self.memo[X]
        cnt = C.parse_formula(X)
        if cnt.get("Si"):
            g = dict(kept=True, track=False, verdict="Si", r=np.nan, ov=0, how="Si (siloxane NH4 adducts are real)")
        elif X in self.protected:
            g = dict(kept=True, track=False, verdict="protected", r=np.nan, ov=0,
                     how="protected identity (reflist-rescue / known / certified)")
        else:
            from peaky.assignment import cleanup as CU
            v, r, ov = self.verdict(X)
            weak = CU.nh4_weak_neutral(X)
            if v == "keep" and CU.nh4_weak_tracked(X):
                # the engine keeps the reading and its tier with a note that the split is open: a
                # source-made amide of a small or mono-oxygenated carbonyl tracks it too, so tracking
                # pins nothing
                g = dict(kept=True, track=False, pin=False, verdict="keep-weak", r=r, ov=ov,
                         how=f"tracks its own {self._parents_txt()} parent (r {r:.2f} over {ov} 2-h bins), but X is "
                             f"small or mono-oxygenated: its amide X+NH3 [M+H]+ tracks it too")
            elif v == "keep":
                # tracking is a TAG only (a check of NH4 tracking against reference identifications): the reading is kept, the split stays
                # open (pin=False) and no level reads it as a fact; gi['track'] carries the tag
                g = dict(kept=True, track=True, pin=False, verdict=v, r=r, ov=ov,
                         how=f"tracks its own {self._parents_txt()} parent, r {r:.2f} over {ov} 2-h bins")
            else:
                am = dict(cnt)
                am["N"] = am.get("N", 0) + 1
                am["H"] = am.get("H", 0) + 3
                ok, _ = C.dbe_ok(am)
                why = GATE_WHY.get(v, "unconfirmed") + (
                    f", r {r:.2f}" if v in ("reject", "ambiguous") and np.isfinite(r) else "")
                if not self.has_ts and v.startswith("presence"):
                    why = NO_TS_WHY
                if not ok:
                    g = dict(kept=True, track=False, verdict="amine-impossible", r=r, ov=ov,
                             how=f"amine {C.format_formula(am)} valence-impossible (kept unconfirmed; {why})")
                elif not weak and (self.nh4_main or v != "presence-reread"):
                    # the engine keeps a multifunctional oxygenate's adduct reading by default (unpinned); on a
                    # side channel (uronium) X's absent parents still refute it
                    g = dict(kept=True, track=False, pin=False, verdict="adduct-default", r=r, ov=ov,
                             how=f"multifunctional oxygenate kept as the NH4 adduct by default ({why})")
                else:
                    g = dict(kept=False, track=False, verdict=v, r=r, ov=ov, how=why, amine=C.format_formula(am))
        self.memo[X] = g
        return g


def protected_neutrals(per_file: dict) -> set:
    """The union of `assign_batch._protected_neutrals` over the per-file ledgers."""
    from peaky.batch import assign_batch as AB
    out = set()
    for led in per_file.values():
        out |= AB._protected_neutrals(led)
    return out


def scan_range(per_file: dict):
    """(first, last) m/z over every per-file row with height > 0 (any role)."""
    import pandas as pd
    lo, hi = [], []
    for led in per_file.values():
        mz = pd.to_numeric(led["mz"], errors="coerce")[pd.to_numeric(led["height"], errors="coerce") > 0]
        lo.append(float(mz.min()))
        hi.append(float(mz.max()))
    return (min(lo), max(hi)) if lo else None


# ---------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------
def _dtxt(ds, k=5):
    return "; ".join(f"{d['neutral']} {d['adduct']}" for d in ds[:k]) + (f" (+{len(ds) - k})" if len(ds) > k else "")


def side_name(ad):
    return SIDE_CHANNEL_NAMES.get(ad) or next((m[ad] for m in V1_SIDE_EXTRA.values() if ad in m), ad)


def _window_only(decs, n, a, nh4_out):
    """Grid readings that fail ONLY the run's context window (the first space
    profile's `context filter` reason), not the committed reading, and not an
    NH4 reading the gate drops or the admissibility rule removes."""
    out = []
    for d in decs:
        if d["ok"] or not d["neutral"] or not str(d["why"]).startswith("context filter"):
            continue
        if d["adduct"] == a and SP.same_formula(d["neutral"], n):
            continue
        if d["adduct"] == "[M+NH4]+" and nh4_out is not None and nh4_out(d["neutral"]):
            continue
        out.append(d)
    return out


def reagent_isobar(pol, a, d, profile: str = "") -> str:
    """The reagent molecule R when the window-excluded reading d is the
    'X plus reagent' isobar of the committed reading (a = d's adduct + R); else ''.
    ``profile`` PAm reads its own molecule (propylamine), not the polarity's."""
    da, dd = SP.adduct_delta(a), SP.adduct_delta(d["adduct"])
    if da is None or dd is None:
        return ""
    diff = {k: da.get(k, 0) - dd.get(k, 0) for k in set(da) | set(dd)}
    diff = {k: v for k, v in diff.items() if v}
    mols = REAGENT_MOLS_BY_PROFILE[profile] if profile in REAGENT_MOLS_BY_PROFILE else REAGENT_MOLS.get(pol, {})
    for name, R in mols.items():
        if diff == R:
            return name
    return ""


def _wtxt(ws):
    return "; ".join(f"{d['neutral']} {d['adduct']} ({str(d['why']).replace('context filter: ', '')})" for d in ws)


def new_gate_info() -> dict:
    return dict(kind="", nh4=[], note="", track=False, window="", inadm=[], isobar="")


LABEL_HELD_NOTE = "15N label not counted: it never pins a split whose committed neutral carries ^N itself"


def _neutral_carries_label(n) -> bool:
    try:
        return C.parse_formula(str(n)).get("^N", 0) > 0
    except Exception:  # noqa: BLE001 -- an unreadable neutral carries no readable ^N
        return False


def label_pins(S, r, n, a, ion_label: bool, *, guard: bool = True) -> bool:
    """Rule 2, the 15N label: the ion carries the reagent's ^N on a ^N adduct, with no label_veto and not marked
    alien. With ``guard`` (the rule as applied; ``guard=False`` asks only whether the label would pin) one guard
    follows, G2: the committed neutral carries no ^N (a reading of the labelled pool never pins, whatever space later
    admits ^N neutrals). The label pins a committed neutral the space calls implausible: a plausibility half was
    checked on graded 15N reference identifications (13 pairs moved, 2 broken, 0 fixed) and dropped."""
    base = bool(ion_label and "^" in a and not _b(r.label_veto) and (n, a) not in S.alien)
    if not base or not guard:
        return base
    return not _neutral_carries_label(n)


def as_built_split(S, r):
    """The split over the decomposition adducts + EVERY side channel, no gate,
    no admissibility or window rule: (pinned, plausible). Only the locked
    channels' 'would open it' note reads it."""
    ctx = S.ctx
    n, a = str(r.neutral_formula), str(r.adduct)
    counts = SP.ion_counts_of(n, a, getattr(r, "ion", None))
    if not counts:
        return False, []
    ads = list(dict.fromkeys(list(ctx.decomp_adducts) + [x for x in SIDE[S.pol] if SP.adduct_delta(x) is not None]))
    decs = ctx.decompositions(counts, n, a, adducts=ads)
    plaus = [d for d in decs if d["ok"] and d["neutral"]]
    self_ok = any(d["adduct"] == a and SP.same_formula(d["neutral"], n) for d in plaus)
    ion_only = _b(r.ion_only) or a in SP.ION_ONLY
    ion_label = ctx.labelled and counts.get("^N", 0) > 0
    if ion_only:
        return False, plaus
    if label_pins(S, r, n, a, ion_label):
        return True, plaus
    if ion_label and "^" not in a:
        return False, plaus
    if len(plaus) == 1 and self_ok:
        return True, plaus
    matched = {x for x in str(r.committed_matched).split(",") if x and x != "nan"}
    for el in ("Br", "Cl"):
        nx = counts.get(el, 0)
        if nx and el in matched and nx > SP.reagent_supply(ads, el):
            keep = [d for d in plaus if d["counts"].get(el, 0) > 0]
            if len(keep) == 1 and keep[0]["adduct"] == a:
                return True, plaus
    return False, plaus


#: row_open's refusal classes (S.row_open_class[(n, a)]): BATCH -- the run has no HC0 table or its table is refused as
#: a whole (refused at load, G6 not passed); ROW -- the table was read for THIS row and refused it on the row's own
#: evidence (another count, null hit, own ion fails, partner occupied, inconsistent, an associated / child line, no
#: line at the ion ...). Only a BATCH refusal lets the own-line opening (own_line_open) decide the row.
HC0_REFUSED_BATCH, HC0_REFUSED_ROW = "batch", "row"
_HC0_BATCH_TAGS = ("no HC0 record", "HC0 table refused (")


def hc0_refusal_class(tag) -> str:
    """BATCH for open_row's table-level refusals ('no HC0 record', 'HC0 table refused (...)'), else ROW."""
    return HC0_REFUSED_BATCH if str(tag or "").startswith(_HC0_BATCH_TAGS) else HC0_REFUSED_ROW


def row_open(S, r, n, a, counts):
    """The row's opened element set (levels.hc0.Opened) or None; the tag of a considered row that did not open goes
    to S.row_open_tags, its refusal class (HC0_REFUSED_BATCH / HC0_REFUSED_ROW) to S.row_open_class. Orbitrap only
    (asserted: a TOF run opens nothing); no table -> nothing opens."""
    from peaky.assignment.levels import hc0 as HC0
    T = getattr(S, "hc0", None)
    tags = S.__dict__.setdefault("row_open_tags", {})
    cls = S.__dict__.setdefault("row_open_class", {})
    cls.pop((n, a), None)
    opts = getattr(S, "level_options", None) or {}
    if opts.get("row_open", "on") == "off":
        return None
    if getattr(S.ctx, "tof_axis", None) is not None:
        return None
    if T is None:
        if getattr(S, "hc0_considered", False):
            tags[(n, a)] = "no HC0 record"
        cls[(n, a)] = HC0_REFUSED_BATCH
        return None
    try:
        mz = float(getattr(r, "mz_trace", None) or r.mz)
    except (TypeError, ValueError):
        mz = float("nan")
    from peaky.chem import chemistry as C
    op, tag = HC0.open_row(T, mz=mz, neutral=n, adduct=a, ion_counts=counts, neutral_counts=C.parse_formula(n),
                           g6_mode=opts.get("hc0_g6", "require"), routes=opts.get("hc0_routes", "off"),
                           vk=opts.get("hc0_vk", "off"),
                           rownull=opts.get("hc0_rownull", HC0.ROW_NULL_READING_DEFAULT))
    if op is None:
        cls[(n, a)] = hc0_refusal_class(tag)
        if tag:
            tags[(n, a)] = tag
    return op


# The own-line opening: on a urea (uronium) or an EasyIC run, chlorine, which the context budgets at zero, opens for
# THIS row on the ion's own measured 37Cl line, with no table and no batch-level gate, up to the ceiling of the
# context's 37Cl-gated organochlorine family (contexts.family_iso_gate). The scope is fixed, whatever families a
# context declares: a reagent profile of OWN_LINE_SCOPE on its own context (the urea profile 'Ur' on 'uronium', the
# EasyIC profile on 'easyic') and chlorine alone (no 34S route; bromine only by its own level-only route below; no
# other positive profile; no negative context: nitrate, 15N nitrate, bromide, iodide stay out). A composed profile
# ('Ur+NH4_14N', 'EasyIC+Ur') is in scope when one of its components is a scope profile AND the run's context is that
# component's own (the composed profile's context: the shared one, else 'ambient-air', which is out): the urea + NH4
# composition on uronium is in, as before; NH4_14N alone on uronium is out; a profile on another profile's context
# (Ur on easyic, EasyIC on uronium) is out. Rows outside the scope are not considered at all (no note). On any adduct
# that brings no chlorine (the own minor line does not depend on the adduct; the organochlorine family itself commits
# [M+H]+ only). It decides only a row the HC0 opening refused for a BATCH-level reason (no table, table refused, G6
# not passed): an HC0 refusal on the row's own evidence binds (row_open_class), and row_open = off opens nothing at
# all.
# Bromine (option br_own_line_open, on; it acts only inside own_line_open / row_open; off = chlorine only) opens the
# same way on exactly the runs in scope, where the context declares Br's LEVEL-ONLY isotope-gated family
# (contexts.level_own_line_families: organobromine on uronium / easyic, Br <= 2; never a pass-3 family, so the grid
# stays closed). An ion carrying Br is tested on its JOINT Br + Cl pattern: 81Br and 37Cl are 0.9 mDa apart (one peak
# on an Orbitrap), so its Br and Cl open together on the merged M+2 / M+4 / M+6 lines, each judged against its merged
# predicted height from the full formula (lines.halo_joint -> pass B's in-memory committed_halo_lines), not each label
# alone: M+2 in band; M+4 (>= 2 halogen atoms) and M+6 (>= 3) are the count lines, read by the chlorine count rule
# (any testable and out of band keeps the row closed; the count is read up to the unbroken run in band, the next
# line not testable noted: '<Br | Br/Cl> count not verified (M+4 not testable)', '... count verified to 2 halogen
# atoms only (M+4 seen, M+6 not testable)'). The 37Cl / 2x37Cl label test is not read for such an ion (its 37Cl
# lines are merged into the 81Br ones). A pair committed on a non-mono line is closed first by the anchor-shift
# guard every own-line route shares (anchor_shift_closed), with its reason. As for chlorine, the same 81Br line
# that opens the row is, through the vote's matched lines, its 4a fact (without that vote match the row is 4b).
#: {reagent profile name: its own context label}: the profiles (and contexts) the own-line opening acts on
OWN_LINE_SCOPE = {"Ur": "uronium", "EasyIC": "easyic"}
OWN_LINE_LABEL = {"Cl": "37Cl"}
#: the element a level-only family may open (contexts.LEVEL_OWN_LINE_FAMILIES), and the halogens it tests jointly
BR_OWN_LINE_LABEL = "81Br"
HALO_JOINT_ELS = ("Br", "Cl")
#: the double-substitution line a count >= 2 also needs in band wherever it was testable (a Cl3 reading's single
#: 37Cl line sits inside a Br1 ion's 81Br line; its 2x37Cl line separates them)
OWN_LINE_LABEL2 = {"Cl": "2x37Cl"}
#: the triple-substitution line: a count >= 3 opened on a seen double line without it is noted (count read to 2)
OWN_LINE_LABEL3 = {"Cl": "3x37Cl"}
OWN_LINE_VIA = "own line"
#: the split_how note of rows one ion's own line opened together (own_line_shared)
OWN_LINE_SHARED = "own line shared: "
#: the split_how note of a row the rule considered and kept closed: ' [own line: <reason>]'
OWN_LINE_CLOSED = "own line: "


def own_line_count_label(el, j) -> str:
    """The own line of ``j`` substituted atoms of ``el``: '37Cl' (j = 1), '2x37Cl', '3x37Cl' ..."""
    one = OWN_LINE_LABEL[el]
    return one if j <= 1 else f"{j}x{one}"


def own_line_count_closed(el, k, tested, labels) -> str:
    """THE count rule, one for every count: a count line of the row's own element (2x37Cl for k >= 2, 3x37Cl for k >= 3
    ...) that was testable and is not in band keeps the row closed -- '<el><k>: own <line> line testable but not in
    band' (the first such line); else ''."""
    if el not in OWN_LINE_LABEL:
        return ""
    for j in range(2, int(k) + 1):
        lab = own_line_count_label(el, j)
        if lab in tested and lab not in labels:
            return f"{el}{k}: own {lab} line testable but not in band"
    return ""


def own_line_option(els) -> str:
    """The level option an own-line opening is attributed to: an opened set containing Br is br_own_line_open's (it
    opens nowhere with that option off), a Cl-only set own_line_open's. ``els``: the opened elements (Opened.els
    pairs, or element symbols)."""
    names = {e[0] if isinstance(e, tuple) else e for e in els or ()}
    return "br_own_line_open" if "Br" in names else "own_line_open"


def own_line_unverified(el, k, tested, labels) -> str:
    """The opening note's caveat of a count the own lines do not pin (the row's testable count lines are all in band:
    own_line_count_closed). The count is read up to the last line of an unbroken run 37Cl, 2x37Cl, ... in band; the
    next line was not testable: '<el> count not verified (2x37Cl not testable)' when only the single line is seen,
    '<el><k> count verified to <el><j> only (<line j> seen, <line j+1> not testable)' above it. Else ''. The level is
    the same either way."""
    k = int(k)
    if k < 2 or el not in OWN_LINE_LABEL:
        return ""
    j = 1
    while j < k and own_line_count_label(el, j + 1) in labels:
        j += 1
    if j >= k:
        return ""
    nxt = own_line_count_label(el, j + 1)
    if j == 1:
        return f"{el} count not verified ({nxt} not testable)"
    return f"{el}{k} count verified to {el}{j} only ({own_line_count_label(el, j)} seen, {nxt} not testable)"


#: the close note of a row committed on a peak that is not its reading's mono line (anchor_shift_closed)
ANCHOR_SHIFT_CLOSED = "committed peak is not the mono line"


def anchor_shift_closed(mz, n, a) -> str:
    """The anchor-shift guard of every own-line route (chlorine and bromine alike): a pair committed on a peak
    ANCHOR_SHIFT_MIN_DA (0.3 Da) or more from its reading's mono ion (its +2 line, say) has its own lines labelled
    off that peak, so their nominals are shifted (its true M+4 reads as 'M+2', its 37Cl line as '-1x37Cl' ...): no
    own line of it opens an element. Returns the close note ('committed peak is not the mono line (+2.00 Da from it;
    its own lines are read off the shifted anchor)') or '' on the mono line, or where the row has no m/z or no ion
    m/z (nothing to judge)."""
    from peaky.assignment.levels import competitors as CP
    try:
        d = float(mz) - C.ion_mz(n, a)
    except Exception:  # noqa: BLE001 -- no m/z, or an adduct without an ion composition: not judged
        return ""
    if not np.isfinite(d) or abs(d) < CP.ANCHOR_SHIFT_MIN_DA:
        return ""
    return f"{ANCHOR_SHIFT_CLOSED} ({d:+.2f} Da from it; its own lines are read off the shifted anchor)"


def own_line_shared(ions, sp) -> None:
    """Rows the own-line route opened on one ion (several readings of the same ion composition) share ONE own line
    (37Cl; 81Br for an ion opened on its merged bromine lines): each such row's split text (``sp[i]['how']``) gets
    ' [own line shared: the same <line> line opens <k> rows (readings of one ion)]'. ``ions``: per row a hashable ion
    key (None: no composition), ``sp``: per row split()'s dict. Levels are unchanged: the note says that one measured
    line is the evidence of all of them."""
    groups = {}
    for i, x in enumerate(sp):
        op = (x.get("gi") or {}).get("opened")
        if op is None or ions[i] is None or OWN_LINE_VIA not in str(getattr(op, "route", "")).split(":", 1)[-1]:
            continue
        groups.setdefault((ions[i], tuple(el for el, _k in op.els)), []).append(i)
    for (_ion, els), idx in groups.items():
        if len(idx) < 2:
            continue
        labs = ", ".join({**OWN_LINE_LABEL, "Br": BR_OWN_LINE_LABEL}.get(el, el) for el in els)
        for i in idx:
            for x in (sp[i], sp[i].get("settle")):        # the partner rule's settled variant reads the same
                if x is not None:
                    x["how"] = f"{x['how']} [{OWN_LINE_SHARED}the same {labs} line opens {len(idx)} rows " \
                               f"(readings of one ion)]"


def own_line_in_scope(space) -> bool:
    """The own-line opening's scope: ``space``'s reagent profile is (or composes) a profile of OWN_LINE_SCOPE and
    the space's context is that profile's own (the urea profile on uronium, the EasyIC profile on easyic)."""
    label = getattr(getattr(space, "ctx", None), "label", None)
    name = str(getattr(getattr(space, "prof", None), "name", "") or "")
    return bool(label) and any(OWN_LINE_SCOPE.get(part.strip()) == label for part in name.split("+"))


def own_line_elements(space, br: bool = False) -> dict:
    """{element: the family ceiling} of the elements the own-line opening may open on ``space``: chlorine, on a space in
    scope (own_line_in_scope) whose context declares its 37Cl-gated family; ``br`` adds bromine, on the same spaces
    only, from the context's level-only families (contexts.level_own_line_families); {} anywhere else."""
    from peaky.chem import contexts as X
    out = {}
    if not own_line_in_scope(space):
        return out
    prof = getattr(space, "ctx", None)
    fams = [(f, False) for f in (getattr(prof, "pass3_families", ()) or ())]
    if br:
        fams += [(f, True) for f in X.level_own_line_families(prof)]
    for fam, level_only in fams:
        el = X.family_iso_gate(fam)
        if el not in OWN_LINE_LABEL and not (level_only and el == "Br"):
            continue
        hi = int(((X.CONTAMINANT_FAMILIES.get(fam) or {}).get("add") or {}).get(el, (0, 0))[1])
        out[el] = max(out.get(el, 0), hi)
    return out


#: the elements an own-line route may open, in the order the close note names them
OWN_LINE_ELEMENT_NAMES = {"Cl": "chlorine", "Br": "bromine"}


def own_line_scope_text(allowed) -> str:
    """The close note's scope words for the elements ``allowed`` gives a route ('chlorine', 'chlorine and bromine')."""
    return " and ".join(name for el, name in OWN_LINE_ELEMENT_NAMES.items() if el in allowed)


def _labels(v) -> set:
    return {x for x in str(v if v is not None else "").split("|") if x and x not in ("nan", "<NA>", "None")}


def _halo_by_nominal(text) -> dict:
    """committed_halo_lines grouped by nominal: {n: (verdict, the entry the note quotes)} -- out where any line
    there is out (that line quoted), in where one is in and none out (the largest in-band line), else untestable."""
    from peaky.assignment.levels import lines as LN
    by: dict = {}
    for e in LN.parse_halo_joint(text):
        by.setdefault(e["nominal"], []).append(e)
    out = {}
    for nom, es in by.items():
        bad = [e for e in es if e["verdict"] == LN.HALO_OUT]
        good = sorted((e for e in es if e["verdict"] == LN.HALO_IN), key=lambda e: -e["ratio"])
        if bad:
            out[nom] = (LN.HALO_OUT, bad[0])
        elif good:
            out[nom] = (LN.HALO_IN, good[0])
        else:
            out[nom] = (LN.HALO_UNTESTABLE, max(es, key=lambda e: e["ratio"]))
    return out


def halo_joint_test(r, counts, halo) -> tuple:
    """The joint Br + Cl test of an ion carrying Br on its merged M+2 / M+4 / M+6 lines (r.committed_halo_lines).
    ``halo`` = {element: count} of the over-budget halogens it opens. Returns (closed note or '', the opening text's
    part, the count caveat or ''): M+2 in band, else closed. The count lines M+4 (>= 2 halogen atoms) and M+6 (>= 3)
    follow the chlorine count rule (own_line_count_closed, own_line_unverified): any of them testable and out of band
    closes the row, whatever the count; else the count is read up to the last line of the unbroken run M+2, M+4, ...
    in band, the next one not testable (or absent from the record): '<Br | Br/Cl> count not verified (M+4 not
    testable)' when only M+2 is seen, '<Br<k>[Cl<k>]> count verified to <j> halogen atoms only (M+<2j> seen, M+<2j+2>
    not testable)' above it."""
    from peaky.assignment.levels import lines as LN
    fh = "".join(f"{el}{k}" for el, k in sorted(halo.items()))
    by = _halo_by_nominal(getattr(r, "committed_halo_lines", ""))
    m2 = by.get(2)
    if m2 is None:
        return f"{fh}: own M+2 line not in band (no line record)", "", ""
    if m2[0] != LN.HALO_IN:
        e = m2[1]
        how = f"in band in {e['n_ok']}/{e['n_test']} files" if m2[0] == LN.HALO_OUT else "not testable"
        return f"{fh}: own M+2 line not in band ({e['label']} {e['ratio']:.3g}x, {how})", "", ""
    n_hal = sum(int(counts.get(el, 0)) for el in HALO_JOINT_ELS)
    count_noms = [nom for nom in LN.HALO_NOMINALS[1:] if n_hal >= nom // 2]
    for nom in count_noms:
        v = by.get(nom)
        if v is not None and v[0] == LN.HALO_OUT:
            e = v[1]
            return (f"{fh}: own M+{nom} line testable but not in band ({e['label']} {e['ratio']:.3g}x, in band in "
                    f"{e['n_ok']}/{e['n_test']} files)", "", "")
    seen = [2] + [nom for nom in count_noms if by.get(nom, ("",))[0] == LN.HALO_IN]
    cl = int(counts.get("Cl", 0)) > 0
    lab = f"{BR_OWN_LINE_LABEL} + {OWN_LINE_LABEL['Cl']} merged" if cl else BR_OWN_LINE_LABEL
    part = f"own {lab} line{'s' if len(seen) > 1 else ''} in band: " + ", ".join(f"M+{x}" for x in seen)
    j = 2                           # the last line of the unbroken run M+2, M+4, ... in band
    while j + 2 in count_noms and j + 2 in seen:
        j += 2
    if not count_noms or j >= count_noms[-1]:
        return "", part, ""
    if j == 2:
        return "", part, f"{'Br/Cl' if cl else 'Br'} count not verified (M+4 not testable)"
    return "", part, f"{fh} count verified to {j // 2} halogen atoms only (M+{j} seen, M+{j + 2} not testable)"


def own_line_open(S, r, n, a, counts):
    """The own-line opening: the row's opened element set (levels.hc0.Opened, route 'own line') or None. Called only
    when the committed neutral is not a plausible decomposition and the HC0 opening gave none for a batch-level
    reason. Orbitrap-class only (a TOF run opens nothing, as row_open); urea (uronium) and EasyIC runs only, chlorine
    and (option br_own_line_open) bromine (own_line_elements); level options own_line_open and row_open. The reason a
    row in scope whose over-budget elements include chlorine (or bromine, option on) stays closed goes to
    S.own_line_tags[(n, a)] (split writes it into split_how); a row outside the scope gets no note. An ion carrying
    Br opens its Br and Cl together on the merged lines (halo_joint_test)."""
    from peaky.assignment import degeneracy as DG
    from peaky.assignment.levels import hc0 as HC0
    tags = S.__dict__.setdefault("own_line_tags", {})
    tags.pop((n, a), None)
    opts = getattr(S, "level_options", None) or {}
    if str(opts.get("own_line_open", "on")).strip().lower() == "off" or opts.get("row_open", "on") == "off":
        return None
    if getattr(S.ctx, "tof_axis", None) is not None:
        return None
    try:
        nc = {k: int(v) for k, v in C.parse_formula(n).items() if v}
    except Exception:  # noqa: BLE001 -- an unreadable neutral opens nothing
        return None
    sp = SP.space_of(S.ctx, n)
    caps = [DG._caps(p) for p in sp.profiles]
    need = {el: k for el, k in nc.items() if el in DG.ELEMENT_CEILING and k > max(c.get(el, 0) for c in caps)}
    br_on = str(opts.get("br_own_line_open", "on")).strip().lower() != "off"
    allowed = own_line_elements(sp, br=br_on)
    if not need or not (set(need) & set(allowed)):
        # not an element-budget refusal of chlorine (or bromine) on a run in scope: the rule has nothing to say
        # (F / P / I / S alone; any run outside the urea (uronium) / EasyIC scope, whatever its context declares)
        return None
    hc0_cls = (getattr(S, "row_open_class", None) or {}).get((n, a))
    if hc0_cls != HC0_REFUSED_BATCH:
        why = (getattr(S, "row_open_tags", None) or {}).get((n, a), "")
        tags[(n, a)] = "the HC0 table refused this row" + (f" ({why})" if why else "")
        return None
    shifted = anchor_shift_closed(getattr(r, "mz", None), n, a)
    if shifted:                     # its own lines were labelled off a non-mono peak: none of them opens anything
        tags[(n, a)] = shifted
        return None
    if _b(getattr(r, "committed_contradicted", False)):
        tags[(n, a)] = "own isotope lines contradict the reading"
        return None
    matched = {x for x in str(getattr(r, "committed_matched", "")).split(",") if x and x not in ("nan", "<NA>")}
    labels = _labels(getattr(r, "committed_matched_lines", ""))
    tested = _labels(getattr(r, "committed_tested_lines", ""))
    own = SP.own_heteroatoms(n, a)
    # an ion whose Br opens by its level-only route tests its Br and Cl jointly on the merged lines
    joint = "Br" in need and "Br" in allowed
    halo = {el: k for el, k in need.items() if joint and el in HALO_JOINT_ELS}
    for el, k in need.items():
        if el not in allowed:
            tags[(n, a)] = f"{el}: no own-line route ({own_line_scope_text(allowed)} only)"
            return None
        if k > allowed[el]:
            tags[(n, a)] = f"{el}{k} over the gated family's ceiling ({el}<={allowed[el]})"
            return None
        if el not in own or counts.get(el, 0) - SP.reagent_supply([a], el) <= 0:
            tags[(n, a)] = f"{el}: the adduct supplies it"
            return None
        if el in halo:
            continue                # tested jointly below
        if el not in matched or OWN_LINE_LABEL[el] not in labels:
            tags[(n, a)] = f"{el}: own {OWN_LINE_LABEL[el]} line not in band"
            return None
        closed = own_line_count_closed(el, k, tested, labels)
        if closed:                  # one count rule: any count line testable and absent closes, whatever the count
            tags[(n, a)] = closed
            return None
    halo_part = halo_cav = ""
    if halo:
        note, halo_part, halo_cav = halo_joint_test(r, counts, halo)
        if note:
            tags[(n, a)] = note
            return None
    els = tuple(sorted(need.items()))
    ok, why = sp.opened(els, int(nc.get("C", 0))).plausible_neutral(nc)
    if not ok:                      # the budget was not the only refusal: opening it would pin nothing
        tags[(n, a)] = f"still not plausible with {''.join(f'{el}{k}' for el, k in els)} open: {why}"
        return None
    full = "".join(f"{el}{k}" for el, k in els)
    st = "".join(f"{el}{k if k > 1 else ''}" for el, k in els)
    rest = [(el, k) for el, k in els if el not in halo]
    labs = ", ".join(OWN_LINE_LABEL[el] for el, _k in rest)
    # a count >= 2 opened on its single line because its double line was not testable says so
    unv = "".join(f"; {u}" for u in (own_line_unverified(el, k, tested, labels) for el, k in rest) if u)
    if halo_cav:
        unv += f"; {halo_cav}"
    parts = ([halo_part] if halo else []) + ([f"own {labs} line in band"] if rest else [])
    return HC0.Opened(els=els, min_c=int(nc.get("C", 0)), text=f"element opened by its own line: {full} "
                      f"({'; '.join(parts)}){unv}", set_text=st,
                      route=";".join(f"{el}:{OWN_LINE_VIA}" for el, _k in els),
                      via_text=f"{full} via {OWN_LINE_VIA}{unv}")


def split_core(S, r, ads):
    """The split over the grid ``ads``: (pinned, how, plausible, label_pin, gate info)."""
    ctx = S.ctx
    n, a = str(r.neutral_formula), str(r.adduct)
    gi = new_gate_info()
    counts = SP.ion_counts_of(n, a, getattr(r, "ion", None))
    if not counts:
        return False, "no ion composition", [], False, gi
    decs = ctx.decompositions(counts, n, a, adducts=ads)
    plaus = [d for d in decs if d["ok"] and d["neutral"]]
    ion_only = _b(r.ion_only) or a in SP.ION_ONLY
    ion_label = ctx.labelled and counts.get("^N", 0) > 0
    if ion_only:
        return False, "ion-only channel (process open)", plaus, False, gi
    # the per-row element opening: the committed neutral is not plausible in the space -- its own isotope pattern (the
    # run's HC0 table) may open its element(s) for this row alone (levels.hc0); step 1 never sees this. On a urea or
    # EasyIC run with no table, or a table refused as a whole (G6 not passed), the ion's own 37Cl line may open chlorine
    # (own_line_open); an HC0 refusal on the row's own evidence keeps the row closed
    if not any(d["adduct"] == a and SP.same_formula(d["neutral"], n) for d in plaus):
        op = row_open(S, r, n, a, counts)
        if op is None:
            op = own_line_open(S, r, n, a, counts)
            ol = (getattr(S, "own_line_tags", None) or {}).get((n, a))
            if ol:
                gi["own_line_closed"] = ol
        if op is not None:
            decs = ctx.decompositions(counts, n, a, adducts=ads, opened=op)
            plaus = [d for d in decs if d["ok"] and d["neutral"]]
            gi["opened"] = op
    if label_pins(S, r, n, a, ion_label):
        return True, "label (the ion carries the reagent's ^N)", plaus, True, gi
    # the label would pin, but G2 held it (the committed neutral carries ^N itself): the rules below decide
    label_held = label_pins(S, r, n, a, ion_label, guard=False)
    if ion_label and "^" not in a:
        lab = [d for d in plaus if "^" in d["adduct"]]
        return False, ("label points to the cluster reading: " + _dtxt(lab, 3) if lab
                       else "the ion carries ^N but no plausible cluster reading"), plaus, False, gi
    # ---- the PAm N-free rule (PAM_NFREE_RULE: declared chemistry, no truth set): the split stays open ----
    if a == "[M+H]+" and profile_of(S) == PAM_PROFILE and "N" not in counts and "^N" not in counts:
        return False, PAM_NFREE_HOW, plaus, False, gi
    # ---- the amine gate (a positive run with [M+NH4]+ in the grid) ----
    gate = S.gate
    note = ""
    inadm_txt = ""
    adm_sfx = ""
    use_gate = gate is not None and "[M+NH4]+" in ads
    gword = getattr(gate, "word", PARENT_WORD_DEFAULT)     # the reagent's adduct ions' word ('propylaminium' on PAm)
    adm_on = use_gate and a == "[M+H]+"      # the NH4 admissibility rule: committed [M+H]+ (amine) readings only

    def adm_refused(Y):
        return adm_on and not gate.nh4_admissibility(Y)["ok"]

    if use_gate:
        if a == "[M+NH4]+":
            # a committed NH4 reading is decided by the gate alone: other decompositions are not looked at and the
            # admissibility rule does not apply (as built; see BACKLOG)
            g = gate(n)
            gi.update(kind="committed NH4", nh4=[(n, g)], track=g["track"])
            if g["kept"] and not g.get("pin", True):
                # kept as the NH4 adduct, but neither its trace (tracking is a tag) nor the default pins the split
                gi["kind"] = "NH4 kept, open"
                return False, ("NH4 adduct reading kept, split open (" + g["how"] + ")"), plaus, False, gi
            if g["kept"]:
                # Si / protected identity / amine valence-impossible: the gate's keep pins (a tracking keep never
                # gets here: pin=False above)
                return True, ("NH4 adduct kept by the amine gate: " + g["how"]), plaus, False, gi
            gi["kind"] = "amine default"
            return False, (f"amine default (NH4 reading unconfirmed: {g['how']}; the engine's gate reads this ion as "
                           f"{g.get('amine', '?')} [M+H]+)"), plaus, False, gi
        nh4_all = [d for d in plaus if d["adduct"] == "[M+NH4]+"]
        bad = [d for d in nh4_all if adm_refused(d["neutral"])]
        nh4 = [d for d in nh4_all if not any(d is x for x in bad)]
        if bad:
            gi["inadm"] = [(d["neutral"], gate.nh4_admissibility(d["neutral"])["why"], gate(d["neutral"])) for d in bad]
            inadm_txt = "; ".join(f"{d['neutral']} [M+NH4]+ -- {gate.nh4_admissibility(d['neutral'])['why']}" for d in bad)
            plaus = [d for d in plaus if not any(d is x for x in bad)]
        res = [(d, gate(d["neutral"])) for d in nh4]
        if adm_on:
            gi["adm"] = [(d["neutral"], gate.nh4_admissibility(d["neutral"])) for d in nh4]
            other = [(Y, ga) for Y, ga in gi["adm"] if ga["present"] and not ga["own_name"]]
            if other:
                adm_sfx = (f" [NH4 admissibility rule: Y's {gword} adduct ion is present under another reading: "
                           + "; ".join(f"{Y} -- {ga['why'].replace(gword + ' adduct ion present: ', '')}"
                                       for Y, ga in other) + "]")
        gi["nh4"] = [(d["neutral"], g) for d, g in res] + [(Y, g) for Y, _w, g in gi["inadm"]]
        kept = [(d, g) for d, g in res if g["kept"]]
        dropped = [(d, g) for d, g in res if not g["kept"]]
        plaus = [d for d in plaus if not (d["adduct"] == "[M+NH4]+" and any(d is x for x, _ in dropped))]
        others = [d for d in plaus if not (d["adduct"] == a and SP.same_formula(d["neutral"], n))
                  and d["adduct"] != "[M+NH4]+"]
        if a == "[M+H]+" and res:
            # an [M+H]+ with an admissible NH4 reading is always OPEN (before the window rules)
            if kept:
                gi["kind"] = "NH4 kept"
                return False, ("NH4 reading kept by the amine gate: " + "; ".join(
                    f"{d['neutral']} [M+NH4]+ ({g['how']})" for d, g in kept)
                    + " -- the committed [M+H]+ (amine) reading is contested"
                    + (f"; also {len(others)} other decomposition(s): {_dtxt(others, 3)}" if others else "")
                    + adm_sfx), plaus, False, gi
            gi["kind"] = "amine default"
            return False, ("amine default (NH4 reading unconfirmed: " + "; ".join(
                f"{d['neutral']} [M+NH4]+ -- {g['how']}" for d, g in dropped) + ")"
                + (f"; also {len(others)} other decomposition(s): {_dtxt(others, 3)}" if others else "")
                + adm_sfx), plaus, False, gi
        if a == "[M+H]+" and bad:
            gi["kind"] = "NH4 inadmissible"
        elif res or bad:
            parts = []
            if dropped:
                gi["kind"] = "NH4 dropped"
                parts.append("NH4 reading not kept by the amine gate: " + "; ".join(
                    f"{d['neutral']} [M+NH4]+ -- {g['how']}" for d, g in dropped))
            if kept:
                gi["kind"] = "NH4 kept" if not dropped else "NH4 kept+dropped"
                parts.append("NH4 reading kept by the amine gate: " + "; ".join(
                    f"{d['neutral']} [M+NH4]+ ({g['how']})" for d, g in kept))
            if bad:
                gi["kind"] = gi["kind"] or "NH4 inadmissible"
                parts.append("NH4 reading inadmissible: " + inadm_txt)
            note = "; ".join(parts)
    gi["note"] = note
    sfx = f" [{note}]" if note else ""
    if label_held:
        sfx += f" [{LABEL_HELD_NOTE}]"
    if use_gate and a != "[M+NH4]+":
        sfx += adm_sfx
    # the inadmissible-NH4 prefix (rows 'only decomposition' .. 'k decompositions'; not 'committed not plausible')
    pre = (f"NH4 reading inadmissible: no {gword} adduct of Y ({inadm_txt}); ") \
        if (a == "[M+H]+" and inadm_txt) else ""
    # ---- the context window; the X+reagent isobar is not excluded by it ----
    nh4_out = None
    if use_gate:
        nh4_out = (lambda Y: adm_refused(Y) or not gate(Y)["kept"])
    win = _window_only(decs, n, a, nh4_out)
    prof = profile_of(S)
    iso = [(d, reagent_isobar(S.pol, a, d, prof)) for d in win]
    iso = [(d, R) for d, R in iso if R]
    if getattr(S.ctx, "tof_axis", None) is not None:
        # the TOF test set: X.R- IS the deprotonated X + R (the same ion), so the acid twin is a reading of the split
        # whatever rule of the space keeps it out -- an element cap (HIO3.NO3- and H2INO6 [M-H]-), a minimum-carbon
        # rule (C4H10O.Br- and C4H11BrO [M-H]-) -- unless it is no closed-shell molecule at all
        iso += [(d, R) for d in decs
                if not d["ok"] and d["neutral"] and not any(d is x for x, _ in iso)
                and not re.search(r"DBE|odd-electron|radical|valence|Senior", str(d["why"]))
                and not (d["adduct"] == a and SP.same_formula(d["neutral"], n))
                for R in [reagent_isobar(S.pol, a, d, prof)] if R]
    if iso:
        gi["isobar"] = "; ".join(f"{d['neutral']} {d['adduct']} (X+{R}; window "
                                 f"{str(d['why']).replace('context filter: ', '')})" for d, R in iso)
        plaus = plaus + [d for d, _R in iso]
        win = [d for d in win if not any(d is x for x, _ in iso)]
        sfx += f" [X+reagent isobar admitted over the context window: {gi['isobar']}]"
    self_ok = any(d["adduct"] == a and SP.same_formula(d["neutral"], n) for d in plaus)
    if len(plaus) == 1 and self_ok:
        if win:      # only the context window removes the other reading(s): disclosed
            gi["window"] = _wtxt(win)
            sfx += f" [pinned only by the context window: {gi['window']}]"
        return True, pre + "only decomposition" + sfx, plaus, False, gi
    # rule (iii), the halogen count: as coded it never fires -- n_el above every grid adduct's supply means every
    # decomposition carries the element, so keep == plaus and "only decomposition" above already decided it
    matched = {x for x in str(r.committed_matched).split(",") if x and x not in ("nan", "<NA>")}
    for el in ("Br", "Cl"):
        nx = counts.get(el, 0)
        if nx and el in matched and nx > SP.reagent_supply(ads, el):
            keep = [d for d in plaus if d["counts"].get(el, 0) > 0]
            if len(keep) == 1 and keep[0]["adduct"] == a:
                wk = [d for d in win if d["counts"].get(el, 0) > 0]
                if wk:
                    gi["window"] = _wtxt(wk)
                    sfx += f" [pinned only by the context window: {gi['window']}]"
                return True, pre + "halogen count" + sfx, plaus, False, gi
    if not self_ok:
        why = next((d["why"] for d in decs if d["adduct"] == a), "")
        return False, (f"committed neutral not plausible ({why}); {len(plaus)} plausible: " + _dtxt(plaus, 4) + sfx), \
            plaus, False, gi
    # the partner rule (level option cluster_partner, off by default): a urea cluster open only against its
    # covalent X+urea [M+H]+ reading is settled as the cluster by its [M+H]+ partner (levels.clusterpartner); the urea
    # profile's cluster adduct only. The split stays OPEN here: a settle is only a candidate (gi['cluster_partner_how'],
    # the pinned text; gi['cluster_partner_window']) that decide.inpass applies after the internal pass as an overlay
    if CPT.in_scope(S, a):
        ok, gi["cluster_partner"], head, gi["cluster_partner_desc"] = CPT.decide(S, r, n, a, plaus)
        if ok:
            wsfx = ""
            if win:      # only the context window removes the other reading(s): disclosed as on 'only decomposition'
                gi["cluster_partner_window"] = _wtxt(win)
                wsfx = CPT.WINDOW_NOTE.format(gi["cluster_partner_window"])
            gi["cluster_partner_how"] = pre + head + f"{len(plaus)} decompositions: " + _dtxt(plaus) + sfx + wsfx
    return False, pre + f"{len(plaus)} decompositions: " + _dtxt(plaus) + sfx, plaus, False, gi


def split(S, r) -> dict:
    """The scale's split of pair ``r`` on source ``S`` (ctx, pol, alien, gate):
    dict(pinned, how, plaus, flags, label_pin, gi). The grid = the decomposition
    adducts and the unlocked side channels; where a LOCKED channel would open a
    pinned split (the unlocked as-built split is open; chloride: a re-run with
    it) the text says so. A urea cluster the partner rule would settle (level option cluster_partner) stays open
    here and carries its settled split under ``settle`` (the same dict, pinned): decide.inpass applies it after the
    internal pass (levels.clusterpartner)."""
    a = str(r.adduct)
    lk = locked_adducts() - OWN_REAGENT_CHANNEL.get(S.pol, set())
    grid = [x for x in S.ctx.decomp_adducts if x not in lk]
    grid += [x for x in SIDE[S.pol] if x not in lk and x not in grid and SP.adduct_delta(x) is not None]
    xside = V1_SIDE_EXTRA.get(S.pol, {})
    x_locked = [ad for ad, nm in xside.items() if is_locked(nm) and ad not in grid]
    grid += [ad for ad, nm in xside.items() if not is_locked(nm) and ad not in grid]   # the side-channel sweep hook
    pinned, how, plaus, lab, gi = split_core(S, r, grid)
    if "cluster_partner" not in gi:
        if CPT.in_scope(S, a):
            gi["cluster_partner"] = CPT.not_reached(S, str(r.neutral_formula), a, pinned, how)
        elif CPT.out_of_scope(S, a):
            gi["cluster_partner"] = CPT.out_of_scope(S, a)
    alt_how, alt_win = gi.pop("cluster_partner_how", None), gi.pop("cluster_partner_window", None)
    alt_gi = dict(gi) if alt_how is not None else None
    out = _split_finish(S, r, a, grid, lk, x_locked, pinned, how, plaus, lab, gi)
    if alt_how is not None:
        if alt_win:
            alt_gi["window"] = alt_win
        out["settle"] = _split_finish(S, r, a, grid, lk, x_locked, True, alt_how, plaus, lab, alt_gi, settled=True)
    return out


def _split_finish(S, r, a, grid, lk, x_locked, pinned, how, plaus, lab, gi, settled=False) -> dict:
    """split()'s texts after split_core: the own-line notes, the locked side channels. ``settled``: the partner
    rule's settled variant (a re-run with the locked side channels keeps it pinned only where the rule would settle
    it there too)."""
    if gi.get("opened") is not None:
        how = f"{how} [{gi['opened'].text}]"
    elif gi.get("own_line_closed"):         # why the own-line opening kept a chlorine row closed
        how = f"{how} [{OWN_LINE_CLOSED}{gi['own_line_closed']}]"
    pu, plu = as_built_split(S, r)
    allmine = {(d["neutral"], d["adduct"]) for d in plaus}
    extra = [d for d in plu if (d["neutral"], d["adduct"]) not in allmine and d["adduct"] != a and d["adduct"] in lk]
    x_open = []
    if pinned and x_locked:
        pc, _hc, plc, _lc, _gc = split_core(S, r, grid + x_locked)
        if settled:
            pc = pc or "cluster_partner_how" in _gc
        if not pc:
            x_open = [d for d in plc if d["adduct"] in x_locked and d["adduct"] != a]
    gi["xside_open"] = "; ".join(f"{d['neutral']} {d['adduct']}" for d in x_open)
    opener = (extra if (pinned and not pu) else []) + x_open
    extra_txt = "; ".join(f"{side_name(d['adduct'])}: {d['neutral']} {d['adduct']}" for d in extra + x_open)
    if pinned and opener:
        names = sorted({side_name(d["adduct"]) for d in opener})
        otxt = "; ".join(f"{side_name(d['adduct'])}: {d['neutral']} {d['adduct']}" for d in opener)
        how = f"{how}; side channels locked ({', '.join(names)} would open it: {otxt})"
    flags = ("locked side channels: " + extra_txt) if (extra or x_open) else ""
    return dict(pinned=bool(pinned), how=how, plaus=plaus, flags=flags, label_pin=bool(lab), gi=gi)
