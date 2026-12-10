"""The enumeration space of a run (step 1 of the evidence scale) and the ion /
adduct composition helpers the scale's steps share.

`Space` is the run's element space exactly as the degeneracy audit builds it
(the context profile + the opened contaminant families, plus the curated
formulas: the pass-0 registry of the polarity and the active reference lists'
closed-shell formulas), over the REAGENT PROFILE's adducts -- or, with
``mixtures=False``, the LEVEL space: the same without cross-family mixtures
(`level_profiles`, D4). It enumerates through
`degeneracy.enumerate_window` with no truncation, answers "is this neutral a
plausible decomposition" (`plausible_neutral`) and widens itself to admit a
committed neutral the filter drops (`relaxed`, the D5 widening): same-class
competitors are then enumerated instead of the pair reading "unique" vacuously.

Pure: no I/O beyond the bundled reference-list catalog.
"""
from __future__ import annotations

import dataclasses

from peaky.assignment import degeneracy as DG
from peaky.assignment import passes
from peaky.assignment import reflists as RL
from peaky.assignment import tiers as T
from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.chem import profiles as PR
from peaky.chem import reagents as RG

# adducts that read the ION only (no neutral + reagent split): never a decomposition channel
ION_ONLY = frozenset({"[M]-."})
# the probe formula adduct_delta reads an adduct's composition off (any formula with every element an adduct can
# remove, in excess)
_DELTA_PROBE = "C20H40N4O20S2"


def ion_counts_of(neutral, adduct, ion=None) -> dict:
    """The ion's element counts (`evidence.ion_composition`: the stored ion
    formula when it carries a charge sign, else neutral + adduct, a labelled
    reagent atom as '^N'), zero counts dropped; {} when unreadable."""
    from peaky.assignment import evidence as EV
    try:
        c = EV.ion_composition(neutral, adduct, ion)
    except Exception:  # noqa: BLE001 -- an unreadable formula / adduct has no composition
        return {}
    return {k: int(v) for k, v in (c or {}).items() if v}


def same_formula(f1, f2) -> bool:
    """Two formulas with the same element counts ('C2H8O2Si1' == 'C2H8O2Si');
    the strings compared when either cannot be parsed."""
    try:
        a = {k: v for k, v in C.parse_formula(str(f1)).items() if v}
        b = {k: v for k, v in C.parse_formula(str(f2)).items() if v}
        return a == b
    except Exception:  # noqa: BLE001
        return str(f1) == str(f2)


_DELTA: dict = {}


def adduct_delta(adduct) -> dict | None:
    """What ``adduct`` adds to (+) or removes from (-) the neutral, per element
    ('^N' kept apart from N), e.g. ``'[M+^NO3]-'`` -> {^N: 1, O: 3}; None for an
    adduct with no composition (``tiers._ion_counts`` cannot read it)."""
    v = _DELTA.get(adduct)
    if v is None:
        base = C.parse_formula(_DELTA_PROBE)
        ic = T._ion_counts(_DELTA_PROBE, adduct, labelled=True)
        v = None if ic is None else {k: ic.get(k, 0) - base.get(k, 0) for k in set(ic) | set(base)}
        _DELTA[adduct] = v
    return v


def reagent_supply(adducts, el: str) -> int:
    """The most atoms of ``el`` any of ``adducts`` adds to the neutral."""
    m = 0
    for ad in adducts:
        dl = adduct_delta(ad)
        if dl:
            m = max(m, dl.get(el, 0))
    return m


def family_elements(family) -> frozenset:
    """The heteroatoms a contaminant family brings beyond the CHO(N) core every
    family sits on (``contexts.CONTAMINANT_FAMILIES[family]['add']``, N left
    out): 'fluorinated' -> {F}, 'halogen_dbp' -> {Cl, Br}, 'nitrate' -> {}."""
    add = (X.CONTAMINANT_FAMILIES.get(family) or {}).get("add", {})
    return frozenset(el for el in add if el in DG.ELEMENT_CEILING and el != "N")


def level_profiles(context, families=()) -> list:
    """D4: the LEVEL space's element spaces -- `degeneracy.space_profiles`
    without cross-family mixtures. The context profile is unchanged; a family's
    profile (the one raising a cap the context sets to zero to the family's
    ceiling) keeps another heteroatom of the context's budget only when an open
    family brings that element too (N, the CHO(N) core, always). With
    'fluorinated' open on a uronium run, a fluorine formula may carry Si
    (siloxane / pdms are open) but not P or S, whose families are not: the
    C15H32FPSi [M+H]+ alias of every CHO urea adduct is no competitor. A
    curated formula is enumerated whatever its elements (as before). Each
    family's profile is the degeneracy audit's own (`space_profiles` on that
    family alone), so a family the audit adds no space for adds none here. An
    isotope-gated family (contexts.family_iso_gate: the positive sources'
    organochlorine / organosulfur_34s) brings no element to another family's
    profile either: it admits its element only on the ion's own line, which no
    mass-only competitor shows (so with 'fluorinated' open on a uronium run an
    F formula still carries no S)."""
    base = X.get_context(context) if isinstance(context, str) else context
    fams = tuple(families)
    bring = [family_elements(f) for f in fams if not X.family_iso_gate(f)]
    open_els = frozenset().union(*bring) if bring else frozenset()
    out = [base]
    for fam in fams:
        profs = DG.space_profiles(base, (fam,))
        if len(profs) < 2:
            continue                 # the family raises no cap the context sets to zero
        prof = profs[1]
        own = family_elements(fam)
        kw = {}
        for el in DG.ELEMENT_CEILING:
            key = f"max_{el}"
            if el == "N" or el in own or el in open_els:
                continue
            cap = getattr(base, key, 0) or 0
            if cap > 0 and (getattr(prof, key, 0) or 0) == cap:
                kw[key] = 0          # the context's budget allows it, but no open family brings it
        prof = dataclasses.replace(prof, **kw) if kw else prof
        if all(prof != p for p in out):
            out.append(prof)
    return out


def heteroatoms(neutral) -> frozenset:
    """The neutral's heteroatoms beyond the CHO(N) core (the elements a
    contaminant family or the context's budget brings: S, P, Si, F, Cl, Br, I);
    empty when unreadable."""
    try:
        cnt = C.parse_formula(str(neutral))
    except Exception:  # noqa: BLE001 -- an unreadable formula carries nothing
        return frozenset()
    return frozenset(el for el, v in cnt.items() if v and el in DG.ELEMENT_CEILING and el != "N")


def own_heteroatoms(neutral, adduct) -> frozenset:
    """The heteroatoms of ``neutral`` its ``adduct`` adds none of: a diagnostic
    isotope line of one of them is the neutral's own (the 81Br line of a Br
    reading as [M+Br]- is the adduct's as much as the neutral's); all of them
    when the adduct is unknown or has no composition."""
    dl = adduct_delta(str(adduct)) if isinstance(adduct, str) and adduct else None
    return frozenset(el for el in heteroatoms(neutral) if not (dl and dl.get(el, 0) > 0))


def _elements_fit(profiles, els) -> bool:
    """One of ``profiles`` allows every element of ``els`` (a cap > 0)."""
    return any(all((getattr(p, f"max_{el}", 0) or 0) > 0 for el in els) for p in profiles)


def space_of(ctx, neutral) -> "Space":
    """D4: the space a reading of ``neutral`` is levelled in -- the level space
    (``ctx.space``) when it admits the neutral, else the SHADOW space
    (``ctx.space_shadow``, the space before D4): a reading that needs a family
    not open on evidence, a cross-family mixture, or one outside both spaces
    (then D5-widened from the shadow, as before) meets its competitors,
    decompositions and aliases exactly as before. A curated formula passes
    every profile (`degeneracy._space_reason`), so it is judged by its
    heteroatoms: one whose elements no level profile carries together and a
    shadow profile does (a perfluoroacid on a run whose fluorine has no
    evidence) is levelled in the shadow too. The narrower level space only
    takes competitors away from the readings it admits."""
    sp = ctx.space
    sh = getattr(ctx, "space_shadow", None)
    if sh is None or not isinstance(neutral, str) or not neutral:
        return sp
    if sp.space_reason(neutral) is not None:
        return sh
    if neutral in sp.curated:
        memo = sp.__dict__.setdefault("_curated_shadow", {})
        hit = memo.get(neutral)
        if hit is None:
            els = heteroatoms(neutral)
            hit = memo[neutral] = bool(els) and not _elements_fit(sp.profiles, els) \
                and _elements_fit(sh.profiles, els)
        if hit:
            return sh
    return sp


def decompositions(space: "Space", counts: dict, neutral, adduct, adducts) -> list[dict]:
    """The ion ``counts`` read as neutral + adduct over ``adducts`` and the
    pair's own ``adduct`` (ion-only channels and adducts without a composition
    skipped): one dict per adduct, ``neutral`` (None when a count goes
    negative), ``ok`` + ``why`` (``space.plausible_neutral``), ``counts``."""
    out = []
    for ad in dict.fromkeys(list(adducts) + [adduct]):
        if ad in ION_ONLY:
            continue
        dl = adduct_delta(ad)
        if dl is None:
            continue
        neu = {k: counts.get(k, 0) - dl.get(k, 0) for k in set(counts) | set(dl)}
        ok, why = space.plausible_neutral(neu)
        f = C.format_formula({k: v for k, v in neu.items() if v > 0}) if all(v >= 0 for v in neu.values()) else None
        out.append(dict(neutral=f, adduct=ad, ok=ok, why=why, counts=neu))
    return out


#: `Space.open_window`: the Van Krevelen windows opened to these bounds (each kept where it is wider)
OPEN_WINDOWS = {"h_to_c": (0.0, 4.0), "o_to_c": (0.0, 4.0), "n_to_c": (0.0, 2.0), "dbe_to_c": (0.0, 2.0)}


class Space(DG.EnumerationSpace):
    """The run's enumeration space: ``reagent`` (a profile name, its adducts
    are the channels), ``context`` (a context name), the run's active reference
    lists (``[(id, version), ...]``) and the opened contaminant ``families``.
    ``context`` may be the run's own ContextProfile (its run-level switches).
    ``mixtures=False``: the level space's profiles (`level_profiles`: no
    cross-family mixtures); True (default): the degeneracy audit's own."""

    def __init__(self, reagent: str, context, reflists_active, families, *, catalog=None, mixtures: bool = True):
        self.prof = PR.resolve(reagent)
        self.ctx = X.as_profile(context)
        self.adducts = list(self.prof.adducts)
        self.reagent = RG.reagent_for_adducts(self.adducts)
        self.polarity = "positive" if any(str(a).rstrip().endswith("+") for a in self.adducts) else "negative"
        cat = RL.load_catalog() if catalog is None else catalog
        act = [cat[x[0]] for x in (reflists_active or []) if x[0] in cat]
        curated = frozenset(passes.known_formulas(self.polarity, getattr(self.ctx, "label", None))) \
            | frozenset(RL.prior_formulas(act))
        self.families = tuple(families)
        self.mixtures = bool(mixtures)
        profs = DG.space_profiles(self.ctx, self.families) if mixtures else level_profiles(self.ctx, self.families)
        super().__init__(profs, curated)
        self._reason: dict = {}
        self.relaxed_note = ""
        self._relaxed: dict = {}

    def canon(self, neutral: str, adduct: str):
        """The canonical ion key; None for any adduct the key cannot read (a
        decoy's wrong adduct outside ``chemistry.ADDUCT_SHIFTS`` still has a
        composition; the enumeration itself only walks ADDUCT_SHIFTS)."""
        k = (neutral, adduct)
        v = self._ion.get(k, 0)
        if v == 0:
            try:
                v = DG._canonical_ion(neutral, adduct)
            except Exception:  # noqa: BLE001
                v = None
            self._ion[k] = v
        return v

    def space_reason(self, neutral: str):
        """None when the space proposes ``neutral``; else why not
        (``degeneracy._space_reason``: the FIRST profile's reason)."""
        r = self._reason.get(neutral, 0)
        if r == 0:
            r = self._reason[neutral] = DG._space_reason(neutral, self.profiles, self.curated,
                                                         hc0_sets=getattr(self, "hc0_sets", frozenset()))
        return r

    def plausible_neutral(self, counts: dict) -> tuple[bool, str]:
        """A decomposition's neutral is plausible: counts >= 0, not empty, no
        labelled reagent atom, an integer DBE >= 0 under Senior's cap
        (``chemistry.dbe_ok``; a curated formula is not exempt from it), then
        inside the run's space (``space_reason``: heteroatom types, the O cap,
        the context's caps and filter; a curated formula passes)."""
        if any(v < 0 for v in counts.values()):
            return False, "negative count"
        cnt = {k: v for k, v in counts.items() if v}
        if not cnt:
            return False, "empty"
        if "^N" in cnt:
            return False, "carries the labelled reagent atom"
        ok, why = C.dbe_ok(cnt)
        if not ok:
            return False, why
        f = C.format_formula(cnt)
        r = self.space_reason(f)
        if r is not None:
            return False, r
        return True, ""

    def enumerate(self, mz: float, lo_ppm: float, hi_ppm: float, channels) -> dict:
        """``{ion_key: (neutral, adduct, ppm)}`` of every plausible ion on
        ``channels`` within [lo_ppm, hi_ppm] at ``mz`` (the reading nearest the
        window's midpoint represents its ion)."""
        return DG.enumerate_window(mz, lo_ppm, hi_ppm, channels, self)

    def open_window(self):
        """This space with every profile's Van Krevelen windows (H/C, O/C, N/C, DBE/C) opened to OPEN_WINDOWS --
        element caps, the minimum-carbon rules, the curated formulas and Senior's rule kept: what the context
        WINDOW alone keeps out (the TOF test set discloses a level that depends on it). Memoised."""
        hit = self.__dict__.get("_open")
        if hit is not None:
            return hit
        profs = []
        for prof in self.profiles:
            kw = {}
            for name, (lo, hi) in OPEN_WINDOWS.items():
                cur = getattr(prof, name, None)
                if cur is not None:
                    kw[name] = (min(cur[0], lo), max(cur[1], hi))
            profs.append(dataclasses.replace(prof, **kw) if kw else prof)
        sp = object.__new__(type(self))
        sp.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_open"})
        sp.profiles = profs
        sp._ok, sp._ion, sp._reason, sp._relaxed = {}, self._ion, {}, {}
        sp._build_spaces()
        sp._open = sp
        self._open = sp
        return sp

    def opened(self, els, min_c: int, *, vk_sets=frozenset()):
        """The per-row element opening: this space with element(s) opened for ONE row by its own isotope pattern --
        ``els`` a sorted tuple of (element, neutral count): each profile's ``max_<el>`` raised to max(current, count)
        (never lowered: a lowered cap would remove competitors and falsely pin a split) and its ``min_C_for[el]``
        lowered to min(current, ``min_c``) (the row's neutral C). Memoised per space on (els, min_c, vk_sets), so two
        rows with the same elements and different C get different spaces and row order changes nothing.

        ``vk_sets`` (levels.hc0.Opened.vk_sets; level option hc0_vk): the (n_Br, n_Cl) sets whose (H+X)/C upper
        bound the context filter does not apply (contexts.filter_by_profile hc0_sets). They are fixed at the
        construction of the FRESH copy (empty filter memos), never set on an existing space."""
        vk = frozenset((int(b), int(c)) for b, c in (vk_sets or ()))
        key = (tuple(sorted(els)), int(min_c), tuple(sorted(vk)))
        memo = self.__dict__.setdefault("_opened", {})
        if key in memo:
            return memo[key]
        profs = []
        for prof in self.profiles:
            kw = {}
            for el, n in key[0]:
                if int(n) > (getattr(prof, f"max_{el}", 0) or 0):
                    kw[f"max_{el}"] = int(n)
            mcf = dict(getattr(prof, "min_C_for", {}) or {})
            ch = {el: min(int(mcf[el]), key[1]) for el, _n in key[0] if el in mcf and key[1] < int(mcf[el])}
            if ch:
                mcf.update(ch)
                kw["min_C_for"] = mcf
            profs.append(dataclasses.replace(prof, **kw) if kw else prof)
        sp = object.__new__(type(self))
        sp.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_opened"})
        sp.profiles = profs
        sp.hc0_sets = vk
        sp._ok, sp._ion, sp._reason, sp._relaxed = {}, self._ion, {}, {}
        sp._build_spaces()
        memo[key] = sp
        return sp

    def relaxed(self, neutral: str):
        """D5: this space widened just enough to admit the committed neutral's
        CLASS -- every profile's element caps, C/O box and Van Krevelen windows
        raised to include it (on its reading that needs the least widening:
        ``contexts.vk_readings``), its halogen / Si minimum-carbon rule lowered
        to its own C, and a context-filter failure of the same kind as its own
        admitted (``accept_kinds``). None when no widening admits it. Memoised."""
        hit = self._relaxed.get(neutral, 0)
        if hit != 0:
            return hit
        cnt = {k: v for k, v in C.parse_formula(str(neutral)).items() if v}
        out = None
        if cnt:
            nC = cnt.get("C", 0)
            profs = []
            for prof in self.profiles:
                # the Van Krevelen reading that needs the LEAST widening (the raw
                # neutral, or a NOx skeleton when the profile reads them --
                # contexts.vk_readings), judged on the windows the filter gives it
                vals, wins = {}, {}
                readings = X.vk_readings(cnt, prof)
                if readings:
                    k, vals = min(readings, key=lambda kr: X.vk_distance(kr[1], X.vk_windows(cnt, prof, kr[0])))
                    wins = X.vk_windows(cnt, prof, k)
                kw = {}
                for el in DG.ELEMENT_CEILING:
                    n = cnt.get(el, 0)
                    if n > (getattr(prof, f"max_{el}", 0) or 0):
                        kw[f"max_{el}"] = n
                if nC > int(getattr(prof, "grid_c_max", 40)):
                    kw["grid_c_max"] = nC
                if cnt.get("O", 0) > int(getattr(prof, "grid_o_max", 30)):
                    kw["grid_o_max"] = cnt.get("O", 0)
                for name, v in vals.items():
                    lo, hi = getattr(prof, name)
                    if not (wins[name][0] <= v <= wins[name][1]):
                        kw[name] = (min(lo, v), max(hi, v))
                mcf = dict(getattr(prof, "min_C_for", {}) or {})
                ch = {el: nC for el, m in mcf.items() if cnt.get(el, 0) >= 1 and nC < m}
                if ch:
                    mcf.update(ch)
                    kw["min_C_for"] = mcf
                profs.append(dataclasses.replace(prof, **kw) if kw else prof)
            sp = object.__new__(type(self))
            sp.__dict__.update(self.__dict__)
            sp.profiles = profs
            sp._ok, sp._ion, sp._reason, sp._relaxed = {}, self._ion, {}, {}
            sp._build_spaces()
            kinds = set()
            why0 = None
            for prof in profs:
                keep, w = X.filter_by_profile(str(neutral), prof)
                if keep:
                    why0 = None
                    break
                why0 = why0 or w
                if w:
                    kinds.add(DG.filter_kind(w))
            sp.accept_kinds = frozenset(kinds) if why0 else frozenset()
            r = sp.space_reason(str(neutral))
            if r is None or (r.startswith("context filter: ")
                             and DG.filter_kind(r[len("context filter: "):]) in sp.accept_kinds):
                sp.relaxed_note = "space widened to admit the committed neutral (" + (
                    self.space_reason(str(neutral)) or "") + ")"
                out = sp
        self._relaxed[neutral] = out
        return out
