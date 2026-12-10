"""Evidence levels -- what the evidence behind a committed formula is worth.

`tier` says whether the engine will *print* a formula (Assigned) or only *offer*
it (Candidate). The evidence level says what the evidence behind a committed
formula is worth, on a scale numbered downward (1 = best) after Schymanski et
al. (2014), Environ. Sci. Technol. 48, 2097, adapted to chemical ionization:
the evidence scale of peaky 0.13.0 (`SCALE_RELEASE`; the vocabulary lives in
peaky.assignment.levels.scale, the machinery in peaky.assignment.levels, the
contract in docs/EVIDENCE_LEVELS.md).

    3c  ion established, the neutral / adduct split pinned (4b or 4a), and
        exactly one compound is known for the neutral formula in the name
        universe, named by a lifting source (levels.naming; claim: identified)
    4a  ion established, split pinned, and a positive fact: a split fact (the
        15N label, a route, the same-air partner, the MS2 reagent release)
        reads "split measured" (NH4 tracking is a tag only); ion facts
        alone (own isotope lines of the neutral's elements) read "ion
        confirmed by a measured line, split by exclusion" (`fact_family`)
        (claim: neutral)
    4b  the neutral formula by exclusion: ion established, split pinned, no
        positive fact testable (claim: neutral, the level gradient's reading)
    4c  the ion formula only: the split open, or the channel reads the ion
        only; the reason in `ion_only_why` (claim: ion)
    5a  a competitor ion is left in the calibrated window (claim: tentative)
    5b  rejected by a check, or nothing could be enumerated or tested
    reagent  a reagent ion or reagent cluster (a bucket, not a level)
    NA  not assessed on this instrument class: the scale needs a width model
        resolving >= 50 000 at m/z 200 (`ORBITRAP_R200`); a TOF-class or
        class-less source reads NA and nothing else is computed

Level 1 (an authentic standard) and the level-2 codes other than 2c (a library
spectrum, MS2 diagnostics) are defined and never assigned; 2c is. One level
per committed M0 row, computed per (neutral_formula, adduct) over a SOURCE:
the batch's pooled files (`level_batch`, every file-count minimum 3;
stamped on the merged ledger by `stamp_merged`) or one file alone
(`apply_levels`, the per-file `evidence` stage, "adapted" minima 1).

Entry points: `apply_levels`, `level_batch`, `stamp_merged`, `level_source`
(any `Source`: `source_from_frames` / `source_from_run_dir`),
`partners_from`, `summarize`, `claim_class`, `summarize_claims`.

THE MERGE VOTE'S EVIDENCE CLASS (private to the vote, never a user-facing
level): the batch merge ranks a cluster's ions by the class of their per-file
readings before the file count (batch/assign_batch.py `_vote`). That class is
computed here, privately, by the pre-0.10.0 decision over the per-file facts
(`_measure` / `_level_pairs` / `_decide` and the `--corroborate` cross set
`vote_cross_neutrals`), so the vote -- the only path from evidence to
assignments -- is unchanged by the scale: `vote_classes` returns 2 (the
formula confirmed and the neutral backed by two axes or a corroborating
source), 1 (the formula confirmed) or 0 (unconfirmed) per M0 row. The facts
`_level_pairs` measures (iso_veto, label_veto, lowconf, below, ion_only, ...)
are also the scale's step-0 inputs.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from peaky import paths as PT
from peaky.assignment import fluorine as FL
from peaky.assignment.ledger import lead_setters
from peaky.assignment.tiers import CAL_MIN_N as _CAL_MIN_N
from peaky.assignment import calpool as _CP
from peaky.assignment.levels import records as _REC
from peaky.assignment.levels import scale as SCALE
from peaky.chem import chemistry as C
from peaky.chem import isotopes as ISO

# version note (this facade carries no __version__; code.module_hashes pins it): the name universe (scale 0.13.0)
# -- stamp_merged stamps the pooled pairs' levels.naming.UNIVERSE_COLUMNS onto the merged ledger (_stamp_universe)

# ---------------------------------------------------------------------------
# the scale (peaky.assignment.levels.scale): levels, buckets, claims, columns
# ---------------------------------------------------------------------------
SCALE_RELEASE = SCALE.SCALE_RELEASE
LEVEL_ORDER = list(SCALE.LEVEL_ORDER)
LEVELS = list(SCALE.LEVELS)
BUCKETS = list(SCALE.BUCKETS)
LEVEL_MEANING = dict(SCALE.LEVEL_MEANING)
CLAIMS = SCALE.CLAIMS
CLAIM_REAGENT = SCALE.CLAIM_REAGENT
CLAIM_NA = SCALE.CLAIM_NA
#: the four claims and the two buckets reported beside them, in that order
CLAIM_KEYS = SCALE.CLAIM_KEYS
CLAIM_IDENTIFIED = SCALE.CLAIM_IDENTIFIED
CLAIM_NEUTRAL = SCALE.CLAIM_NEUTRAL
CLAIM_ION = SCALE.CLAIM_ION
CLAIM_MEANING = dict(SCALE.CLAIM_MEANING)
#: the columns every committed M0 row carries (empty off M0)
COLUMNS = SCALE.COLUMNS
#: in-memory only: the internal pass's raw tokens (tables write anchor_kind / anchor_why; `for_output`)
INTERNAL_COLUMNS = SCALE.INTERNAL_COLUMNS
#: column names only a ledger levelled before the scale carries (no new field takes one)
RESERVED_OLD_COLUMNS = SCALE.RESERVED_OLD_COLUMNS
for_output = SCALE.for_output
claim_class = SCALE.claim_class
summarize = SCALE.summarize
summarize_claims = SCALE.summarize_claims
#: THE side-channel switch: formate, acetate, CO3-, O2-, O3-, NH4+ (except a
#: positive run's own [M+NH4]+), Na+ and chloride never enter the split grid or
#: the route classes while locked. UNLOCKED is the sweep hook: a channel name
#: there (e.g. "formate") is unlocked alone.
SIDE_CHANNELS_LOCKED = True
UNLOCKED: frozenset = frozenset()

# ---------------------------------------------------------------------------
# the merge vote's private evidence class (the pre-0.10.0 decision; never shown). The trunk codes and
# the vote classes are defined in peaky.assignment.levels.scale (TRUNK_*); the names here are kept.
# ---------------------------------------------------------------------------
_SERIES_ORDER = list(SCALE.TRUNK_ORDER)
#: the vote's class 2: the neutral established (a curated identity or class,
#: the acid branch, or two axes with one outside the channel) -- plus any
#: reading the --corroborate source backs (`_AXES` 'corroborated')
_VOTE_GOOD = SCALE.TRUNK_VOTE_GOOD
#: the vote's class 1: the formula or the ion confirmed, the neutral not
_VOTE_MID = SCALE.TRUNK_VOTE_MID
#: a TOF-class source's vote reads only what a TOF resolves from its noise: class 2 a curated identity
#: (`_VOTE_TOF_GOOD`) or the --corroborate source's agreement; class 1 an in-band isotope line of a heavy
#: diagnostic element (`TOF_VOTE_ELEMENTS`: 37Cl, 81Br -- the reagent's 81Br satellite included; the lines the TOF
#: levels count, levels.context.TOF_DIAG_LINES). A 13C / 34S / 18O line, a ladder anchor, a second channel or the
#: acid branch found by exact mass in one file gives a TOF reading no class: on R ~ 10^4 a weak line finds them by
#: chance, and a high-carbon reading's big M+1 is found where a small cluster's is not, so those classes let 2-3
#: files out-vote the many that read the line otherwise
_VOTE_TOF_GOOD = SCALE.TRUNK_VOTE_TOF_GOOD
TOF_VOTE_ELEMENTS = frozenset({"Cl", "Br"})
#: the in-band line each heavy vote element is read on (as levels.context.TOF_DIAG_LINES)
TOF_DIAG_LINES_OF = {"Cl": "37Cl", "Br": "81Br"}
#: what a vote note prints for a class (never a level name)
VOTE_CLASS_TEXT = {2: "neutral backed", 1: "formula confirmed", 0: "unconfirmed"}
VOTE_CLASS_MEANING = {
    2: "the formula is confirmed and the neutral backed by two axes or a corroborating source",
    1: "the formula is confirmed",
    0: "unconfirmed: exact mass alone, or the reading argues with itself",
}
_SERIES_COLUMNS = ("evidence_level", "evidence_axes", "level_reason", "n_plausible_structures", "claim")
#: the four axes of the private decision, in the order its axes string lists them
_AXES = ("iso", "chan2", "anchor", "corroborated")


def _series_claim(level) -> str:
    """The private decision's own claim column (kept so `_level_pairs` returns
    the frame it always did; read by nothing user-facing)."""
    if level is None or (not isinstance(level, str) and pd.isna(level)):
        return "tentative"
    lv = str(level).strip()
    if lv in _VOTE_GOOD:
        return "identified"
    if lv in _VOTE_MID:
        return "ion"
    return "tentative"


#: what the batch checks and the vote class read per file -- `trim()` keeps these of a ledger
PREDICATE_COLUMNS = (
    "role", "peak_id", "parent_peak_id", "iso_label", "neutral_formula", "adduct",
    "ion_formula", "mz", "height", "tier", "method", "confidence", "tied",
    "below_assignability", "degeneracy_density", "degeneracy_note", "resolvability",
    "series_unit", "anchor_peak_id", "isotopologues", "ppm_error_cal", "occurrence",
    # C19(c): the lead half of the old below_assignability (ledger.ASSIGNABILITY_FLAGS);
    # a ledger written before the split has no such column and reads False
    "tentative_lead",
    # C11+b: which setter made a row a lead (ledger.LEAD_BY); a ledger written
    # before it has no such column
    "lead_by",
)
#: the row's series credit was withheld by the tier stage (fluorine.series_alias_holds:
#: its 15N alias takes the same series steps). `trim` carries it as this flag --
#: read off the tier_reason mark, and only where a row carries one -- so the
#: per-file frames a batch keeps hold no reason text
SERIES_HELD = "series_held"


#: the row's fluorine is read off a CF2 ladder that is lifted but not full (fluorine.LIFT_HELD_MARK in
#: its tier_reason or commentary): the reading is not refused, but its F count is not confirmed --
#: the evidence scale's fluorine 5a ceiling applies (levels.decide.FLUORINE_LADDER_REASON). `trim`
#: carries it as this flag
LADDER_HELD = "fl_ladder_held"


def ladder_held(frame: pd.DataFrame) -> pd.Series:
    """Per row: its fluorine rests on a CF2 ladder that lifted the refusal but is not full.
    Read off the LADDER_HELD flag a `trim` frame carries, else off the tier_reason /
    commentary text (fluorine.LIFT_HELD_MARK); False where none is present."""
    if LADDER_HELD in frame.columns:
        return frame[LADDER_HELD].map(truthy).astype(bool)
    out = pd.Series(False, index=frame.index, dtype=bool)
    for c in ("tier_reason", "commentary"):
        if c in frame.columns:
            out |= frame[c].astype(str).str.contains(FL.LIFT_HELD_MARK, regex=False)
    return out


def series_held(frame: pd.DataFrame) -> pd.Series:
    """Per row: the tier stage withheld its series credit (the `anchor` axis
    does not count it). Read off the SERIES_HELD flag a `trim` frame carries,
    else off the tier_reason mark (fluorine.SERIES_ALIAS_MARK); False where
    neither column is present."""
    if SERIES_HELD in frame.columns:
        return frame[SERIES_HELD].map(truthy).astype(bool)
    if "tier_reason" in frame.columns:
        return frame["tier_reason"].astype(str).str.contains(FL.SERIES_ALIAS_MARK, regex=False)
    return pd.Series(False, index=frame.index, dtype=bool)

# Natural abundance of the heavy isotope relative to the light one, for the
# satellite the audit looks for. 13C is per carbon and computed from the ion.
ISOTOPE_ABUNDANCE = {"34S": 0.0443, "37Cl": 0.3196, "81Br": 0.9728, "29Si": 0.0508, "30Si": 0.0335}
C13_PER_CARBON = 0.0107
#: 15N and 18O are expected per atom of the ion, like 13C per carbon (heavy /
#: light natural abundance; a caret '^N' atom is already 15N and is not counted)
PER_ATOM_ABUNDANCE = {"15N": ("N", 0.00368 / 0.99632), "18O": ("O", 0.00205 / 0.99757)}
RATIO_LO, RATIO_HI = 0.5, 2.0
#: an ion carrying Br or Cl owns its M+2 region: the 81Br / 37Cl line (97 % /
#: 32 % per atom) sits 6.3 / 7.2 mDa from an 18O satellite -- one peak on a TOF,
#: a shoulder on an Orbitrap -- so an '18O' line of such an ion is not measured
#: (and a bromide ion showing an '18O' line with no 81Br line contradicts itself)
M2_OWNERS = ("Br", "Cl")
#: the atoms an isotope child's tag measures, as a key of the UNFOLDED ion
#: composition: '13C' / '13C2' -> C, '81Br' / '2x81Br' / '81Br2' / '81Br(pair)'
#: -> Br, '15N' -> N (the 14N atoms), '14N' (the light line of a 15N label) ->
#: '^N' (the labelled atoms). A generic 'M+n' child ('M') names none.
_TAG_ELEMENT = re.compile(r"^(?:\d+x)?\d+([A-Z][a-z]?)\d*(?:\(pair\))?$")

BARE_ADDUCTS = {"[M-H]-"}
CLUSTER_ADDUCTS = {"[M+NO3]-", "[M+15NO3]-", "[M+^NO3]-", "[M+Br]-", "[M+HBr+Br]-", "[M+CO3]-"}
#: ION-ONLY rows (the `ion_only` stage, cleanup.commit_ion_only_electron_attachment):
#: the +1.0078 Da electron-attachment line beside a committed [M-H]- acid,
#: committed on this adduct with method `ion_only:*`. The composition is pinned
#: (exact mass, own 13C); the ionization process and the neutral are open. Such a
#: row is levelled on its own satellite alone -- a held 4b with one (the retired 4d), 5a without -- and
#: is kept OUT of the per-neutral pools in both directions: it never gives its
#: parent a second channel (`chan2`) or the acid branch, never takes an axis from
#: the parent, and never corroborates (or is corroborated by) another source.
ION_ONLY_ADDUCTS = {"[M]-."}
ION_ONLY_METHOD_PREFIX = "ion_only:"
#: ACID-CLUSTER rows (Y [M+HNO3+NO3]-, assignment/acid_clusters.py): the cluster of
#: an anchor Y the file committed, on a channel the file opened because of those
#: very anchors. The ion is pinned; whether it is Y's cluster or the organonitrate
#: Y + HNO3 is not (the same ion). Levelled like an ion-only row: its claim is at
#: most 'ion' (4c, "ion formula only"), and it is kept OUT of the per-neutral pools
#: in both directions -- never Y's second channel, acid branch or anchor (that would
#: be circular: the gate opened on Y's own anchors).
ACID_CLUSTER_ADDUCTS = frozenset(C.ACID_CLUSTER_CHANNELS) | {"[M+H^NO3+^NO3]-"}   # + the labelled cluster


def is_acid_cluster(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows read on an acid-cluster channel (ACID_CLUSTER_ADDUCTS)."""
    return _col(frame, "adduct", "").fillna("").astype(str).isin(ACID_CLUSTER_ADDUCTS)
RESOLVED = {"resolved", "isolated"}
LOW_CONFIDENCE = {"Low", "Suspect"}
# The heavy satellite a reagent halogen contributes. Iodine is monoisotopic, so
# an iodide reagent can never produce a reagent-only isotope pattern.
HALOGEN_SATELLITE = {"Br": "81Br", "Cl": "37Cl", "I": None}
#: an Orbitrap-class width model resolves at least this at m/z 200 (the batch
#: checks' split, batch/iso_checks.ORBITRAP_R200)
ORBITRAP_R200 = 50_000.0


def instrument(resolution) -> tuple[str | None, object]:
    """(class, FWHM) of a width model -- a chem.resolution.Resolution, its
    `as_dict` (a run's batch_summary `resolution`) or a resolving power:
    ('orbitrap' | 'tof', FWHM(m/z) in Da). (None, None) without one: the
    source is class-less (a ledger CSV, a fixture, an old run)."""
    from peaky.chem.resolution import Resolution
    if resolution is None:
        return None, None
    if isinstance(resolution, dict):
        if resolution.get("coef") is None:
            return None, None
        rp = Resolution.from_dict(resolution)
    else:
        rp = Resolution.coerce(resolution)
    r = rp.r_at(200.0)
    return ("orbitrap" if np.isfinite(r) and r >= ORBITRAP_R200 else "tof"), rp.fwhm

#: Scope of each pass-0 family (passes/directors.py `_known_species`): a family
#: whose entries are hand-listed compounds asserts a COMPOUND; one generated from
#: a formula loop asserts a CLASS. A property of the registry, not of the level:
#: 2b needs compound scope AND a one-structure formula in the isomer space. A
#: family not listed here is read as a class (it can be 3a, never 2b).
KNOWN_FAMILY_SCOPE = {
    "atmospheric": "compound",
    "reactive_iodine": "compound",
    "ambient_inorganic": "compound",
    "nitroaromatic": "compound",
    "cyclosiloxane": "compound",
    "indoor_sulfur": "compound",
    "organophosphate": "compound",
    "organothiophosphate": "compound",
    "easyic_hydride": "compound",
    "perfluoroacid": "class",
    "chlorinated_paraffin": "class",
    "contaminant:silanediol": "class",
}


def family_scope(family: str) -> str:
    """`compound` or `class` for a pass-0 family name (unknown -> class)."""
    return KNOWN_FAMILY_SCOPE.get(str(family), "class")


# ---------------------------------------------------------------------------
# null-safe cell readers (the script's, verbatim in behaviour)
# ---------------------------------------------------------------------------
def truthy(value) -> bool:
    """Null-safe truthiness: NaN, NA, None and 'false'/'' are all False.
    `bool(numpy.nan)` is True and once inflated 5b by 127 rows."""
    if value is None or value is pd.NA:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def first_word(value) -> str:
    """The grade a `confidence` cell opens with ('High (0.91)' -> 'High')."""
    if not isinstance(value, str):
        return ""
    parts = value.split()
    return parts[0] if parts else ""


def as_list(value) -> list:
    """A ledger cell holding a repr'd / JSON list, or nothing at all.

    The ledger writes the server-attributed satellite list with json.dumps, so a
    line without a per-line score carries `null`; the reference script's
    `ast.literal_eval` cannot read that and counts such a list as empty. JSON is
    tried first here so the list is read as written; a cell neither parser
    reads is empty."""
    if not isinstance(value, str) or not value.strip():
        return []
    parsed = None
    try:
        import json
        parsed = json.loads(value)
    except Exception:
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            return []
    return list(parsed) if isinstance(parsed, (list, tuple)) else []


def count_element(formula, element: str) -> int:
    """How many of `element` a formula carries; 0 when it carries none."""
    if not isinstance(formula, str):
        return 0
    match = re.search(element + r"(\d*)(?![a-z])", formula)
    if not match:
        return 0
    return int(match.group(1)) if match.group(1) else 1


def expected_ratio(tag: str, ion_formula, committed: dict | None = None) -> float:
    """The natural height ratio of an isotope line to its parent (C11+c: the
    count-aware expectation relative to the COMMITTED parent line, `committed`
    its heavy configuration, {} / None = the mono line): the joint probability
    of the label's heavy atoms over the ion's atoms (13C per carbon, 13C2
    C(n, 2) x 0.0107^2, one of two Br 2 x 0.9728, 15N / 18O per atom) divided
    by the committed line's; 0.0 when there is none (such a line is never in
    the band: an element the ion lacks, an '18O' line of a Br / Cl ion, a
    '14N' line, a generic 'M' label). The levels read every child through
    chem/isotopes.resolve_child; this is its parent-relative reading."""
    counts = {e: v for e, v in C.parse_formula(str(ion_formula or "")).items() if v}
    shift = ISO.resolve_child(tag, counts, {}, 0.0)["shift"]
    r = ISO.resolve_child(tag, counts, dict(committed or {}), shift if np.isfinite(shift) else 0.0)
    return float(r["expected"])


def tag_element(tag) -> str | None:
    """The composition key an isotope child's tag measures (see `_TAG_ELEMENT`)."""
    tag = str(tag).strip()
    match = _TAG_ELEMENT.match(tag)
    if not match:
        return None
    return "^N" if tag.startswith("14N") else match.group(1)


def neutral_elements(neutral, ion) -> set[str]:
    """The elements whose isotope line speaks for the NEUTRAL (C17): the neutral
    supplies MORE THAN HALF of the ion's atoms of the element. A 15N line of a
    urea adduct of an N-free neutral, the 81Br line of a bromide adduct, or the
    18O line of formic acid's nitrate cluster (2 of 5 O) measure the reagent;
    the 18O line of a C10H16O4 urea adduct (4 of 5 O) measures the neutral.
    Counted on the unfolded composition: a natural 15N line measures the 14N
    atoms, so a labelled adduct's '^N' is not the neutral's N."""
    own = C.parse_formula(str(neutral or ""))
    ion_counts = C.parse_formula(str(ion or ""))
    return {el for el, n in own.items() if n > 0 and 2 * n > ion_counts.get(el, 0)}


def ion_composition(neutral, adduct, ion) -> dict:
    """The ION's element counts: its stored ion formula when that carries a
    charge sign, else neutral + adduct (a ledger row can hold the NEUTRAL in
    `ion_formula` -- then the reagent's atoms are only in the adduct). A
    labelled reagent atom is '^N' either way ('[M+^NO3]-' adds 15N, not N:
    read as 14N the ion's mass sits 0.997 Da low)."""
    s = str(ion or "").strip() if not (isinstance(ion, float) and np.isnan(ion)) else ""
    if s.endswith(("+", "-")):
        return C.parse_formula(s)
    from peaky.assignment.tiers import _ion_counts
    return _ion_counts(str(neutral or ""), str(adduct or ""), labelled=True) or C.parse_formula(s)


def carries_reagent(neutral, adduct, ion, halogen) -> bool:
    """The ION carries more of the reagent halogen than the neutral does: only
    then can a line of it be the reagent's (an 81Br line of a Br-free ion, or of
    a brominated neutral's nitrate cluster, is not the bromide reagent's). The
    reagent-only flag reads this alone since C11+c released the 2026-09-27 hold
    on Br-free ions: under the count-aware band a Br-free ion's 81Br line is no
    line of it (expected 0, never in band), so its own pattern refutes the
    reading instead of the flag holding it at the held 4b (the retired 4d)."""
    if not halogen:
        return False
    return ion_composition(neutral, adduct, ion).get(halogen, 0) > C.parse_formula(str(neutral or "")).get(halogen, 0)


def is_ion_only(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows the ion-only stage wrote: an ION_ONLY_ADDUCTS
    adduct carrying an `ion_only:` method, or (a merged ledger, which has no
    method column) an `ion_only_of` link."""
    adduct = _col(frame, "adduct", "").fillna("").astype(str).isin(ION_ONLY_ADDUCTS)
    method = _col(frame, "method", "").fillna("").astype(str).str.startswith(ION_ONLY_METHOD_PREFIX)
    mask = adduct & method
    if "ion_only_of" in frame.columns:
        mask = mask | (adduct & frame["ion_only_of"].notna())
    return mask


def _col(frame: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    """The column if the frame has it, a constant column if it does not."""
    if name in frame.columns:
        return frame[name]
    return pd.Series([default] * len(frame), index=frame.index, dtype=object)


# ---------------------------------------------------------------------------
# the isomer space
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _isomer_space_cached(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["formula"] = df["formula"].astype(str).str.strip()
    df["n_plausible_structures"] = pd.to_numeric(df["n_plausible_structures"], errors="coerce").astype("Int64")
    return df


def load_isomer_space(path: str | None = None) -> pd.DataFrame:
    """`peaky/data/isomer_space.csv` (or `path`): formula, n_plausible_structures,
    family, name, rationale. One row per formula a pass-0 family can commit."""
    return _isomer_space_cached(os.path.abspath(path or PT.pkg_data("isomer_space.csv"))).copy()


def _structures(isomer_space: pd.DataFrame | None) -> dict:
    space = load_isomer_space() if isomer_space is None else isomer_space
    return dict(zip(space["formula"].astype(str), space["n_plausible_structures"]))


# ---------------------------------------------------------------------------
# the source
# ---------------------------------------------------------------------------
#: `halogen=` default of the level entry points: name it from the committed
#: cluster adducts (`detect_reagent_halogen`), for a caller that knows no channels.
DETECT_HALOGEN = "detect"


def channel_halogen(adducts) -> str | None:
    """The reagent halogen named by a run's DECLARED analyte channels (C43): Br
    for a channel set holding [M+Br]- or [M+HBr+Br]- (a bromide or mixed
    nitrate/bromide reagent), likewise Cl / I; None for a halogen-free set.

    The run's profile says which reagent it is; a count of the committed cluster
    adducts (`detect_reagent_halogen`) only guesses it, and on a mixed Br-/NO3-
    TOF it flips with every change that moves a few readings between the two
    channels (3907 [M+NO3]- to 3847 [M+Br]- per-file M0 on the rebased trunk:
    None, and the reagent-81Br rule went off for the whole run)."""
    for a in adducts or ():
        a = str(a).strip()
        for x in ("Br", "Cl", "I"):
            if a in (f"[M+{x}]-", f"[M+H{x}+{x}]-"):
                return x
    return None


def detect_reagent_halogen(m0: pd.DataFrame) -> str | None:
    """The halogen of the channel's commonest CLUSTER adduct, or None.

    A bromide channel clusters on Br; a nitrate channel does not, even when a
    stray `[M+Br]-` row is present (two against 346 `[M+NO3]-` on a real
    nitrate channel). Counting only cluster adducts separates the two without
    naming any instrument."""
    adducts = _col(m0, "adduct").dropna().astype(str)
    clusters = adducts[adducts.isin(CLUSTER_ADDUCTS)]
    if clusters.empty:
        return None
    top = clusters.value_counts().idxmax()
    for halogen in ("Br", "Cl", "I"):
        if count_element(top, halogen):
            return halogen
    return None


#: rule K's one-channel fold: on a labelled-nitrate batch the 14N and the 15N
#: nitrate cluster of one neutral are one channel seen through the reagent's two
#: isotopologues, never two
LABEL_FOLD = {"[M+NO3]-": "[M+^NO3]-", "[M+15NO3]-": "[M+^NO3]-"}


#: the lead setters a halogen lock answers (rule H, C11+b; ledger.LEAD_SETTERS):
#: a speculative residual fit (its three reasons), a reference-list match too dim
#: to confirm its isotopes and -- only where the locked halogen is its sole
#: violation (`budget_ok`, the CF2 analogue) -- a commit outside the element
#: budget. The radical anion and the reagent-N re-read are never lifted: their
#: neutrals carry no halogen, and the radical anion's Low confidence stays hard
#: (the reagent-N re-read is a lead only on a ledger written before cleanup 0.7).
LIFTABLE_LEADS = frozenset({"spec_n3", "spec_gapfill", "spec_minor", "reflist_dim", "off_budget"})


def lead_liftable(setters, budget_ok: bool) -> bool:
    """Whether a lock lifts one lead row whose `lead_by` names `setters`: every
    setter liftable, the element budget's only where `budget_ok`. A row with no
    code (a ledger written before `lead_by`) may be the budget setter's: it lifts
    only where `budget_ok`."""
    setters = frozenset(setters or ())
    if not setters:
        return bool(budget_ok)
    return setters <= LIFTABLE_LEADS and ("off_budget" not in setters or bool(budget_ok))


_NO_LINES = ISO.line_facts([], None)


def _num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _judge_children(frame: pd.DataFrame, role: pd.Series, m0: pd.DataFrame, *, satellite, resolution,
                    per_file: bool, heavy: dict | None = None) -> tuple[dict, list]:
    """The isotope children and lists of one source judged against their
    committed parents (chem/isotopes.judge_source): ({(neutral, adduct): the
    facts its kept lines give (isotopes.line_facts)}, [one bool per m0 row: its
    isotopologues list holds a line that answers the same question]).
    `heavy` (a dict; the strict cross set only) receives {(neutral, adduct):
    {element of `TOF_VOTE_ELEMENTS`: the most heavy atoms of it that a kept,
    in-band line of the pair carries}} (`_pair_heavy_lines`)."""
    klass, fwhm = instrument(resolution)
    files = m0["__file"].astype(str)
    pids = m0["peak_id"].astype(str)
    ions = m0["ion_formula"]
    counts_of: dict = {}
    parents: dict = {}
    pair_of: dict = {}
    for f, pid, n, a, ion, mz, h, pc in zip(files, pids, m0["__neutral"], m0["__adduct"], ions, m0["mz"],
                                            m0["height"], m0["ppm_error_cal"]):
        key = (f, pid)
        if key in parents:
            continue
        ck = (n, a, ion if isinstance(ion, str) else "")
        if ck not in counts_of:
            counts_of[ck] = ({e: v for e, v in ion_composition(n, a, ion).items() if v}, ISO.ion_sign(ion, a))
        counts, sign = counts_of[ck]
        parents[key] = dict(mz=_num(mz), height=_num(h), pcal=_num(pc), counts=counts, sign=sign)
        pair_of[key] = (n, a)
    iso = frame[role == "iso_child"]
    children = []
    if len(iso) and parents:
        labels = _col(iso, "iso_label")
        for f, pid, par, lab, mz, h in zip(iso["__file"].astype(str), _col(iso, "peak_id").astype(str),
                                           _col(iso, "parent_peak_id"), labels, _col(iso, "mz"), _col(iso, "height")):
            if not isinstance(par, str) and pd.isna(par):
                continue
            key = (f, str(par))
            if key not in parents:
                continue
            lab = str(lab).strip() if pd.notna(lab) else ""
            if not lab.split("+")[0].strip():
                continue
            children.append(dict(file=f, peak_id=pid, parent=str(par), label=lab, mz=_num(mz), height=_num(h)))
    lists = []
    for f, pid, v in zip(files, pids, m0["isotopologues"]):
        entries = as_list(v)
        lists.append((f, pid, entries))
    readable = frame[role.isin(["M0", "iso_child"])]
    rows = {str(f): (pd.to_numeric(_col(g, "mz"), errors="coerce").to_numpy(float),
                     pd.to_numeric(_col(g, "height"), errors="coerce").to_numpy(float),
                     _col(g, "peak_id").astype(str).to_numpy(object))
            for f, g in readable.groupby(readable["__file"].astype(str), sort=False)}
    judged = ISO.judge_source(children, parents, [x for x in lists if x[2]], rows, klass=klass, fwhm=fwhm,
                              guard=per_file)
    kept: dict = {}
    for c, verdict in zip(children, judged["children"]):
        if verdict["keep"]:
            kept.setdefault(pair_of[(c["file"], c["parent"])], []).append(verdict)
    if heavy is not None:
        for k, vs in kept.items():
            for v in vs:
                if not v["ok"] or not v.get("heavy"):
                    continue
                for iso_, n in v["heavy"].items():
                    el = ISO.ISOTOPE_ELEMENT.get(iso_)
                    if el in TOF_VOTE_ELEMENTS and int(n) > heavy.setdefault(k, {}).get(el, 0):
                        heavy[k][el] = int(n)
    # the neutral's atoms of the reagent halogen: what the adduct supplies is the rest (D4's full-count line)
    halogen = ISO.ISOTOPE_ELEMENT[satellite] if satellite else None
    facts = {k: ISO.line_facts(v, satellite, C.parse_formula(str(k[0])).get(halogen, 0) if halogen else 0)
             for k, v in kept.items()}
    listed = iter(judged["lists"])
    list_ok = [bool(next(listed)) if entries else False for _f, _p, entries in lists]
    return facts, list_ok


def _measure(frame: pd.DataFrame, *, halogen: str | None, alien=None, fold=None, lift=None,
             resolution=None, per_file: bool = False) -> pd.DataFrame:
    """One row of evidence per (neutral, adduct) the source committed. `frame`
    carries a `__file` column (the file each row came from). `resolution`: the
    source's width model (`instrument`), None for a class-less source;
    `per_file`: the source is one file levelled inside its run. `alien` (rule K):
    {(neutral, adduct)} kept out of the per-neutral pools in both directions,
    like an ion-only row; `fold` maps adducts that count as one channel. `lift`
    (rule H): {(neutral, adduct): lock fact} -- a pair it names whose flagged
    rows are all liftable leads (`lead_liftable`) and none below assignability
    is lifted: its lead reads False, the lock is its isotope axis, and its
    anchor / second channel / acid branch are read over unflagged rows only."""
    role = _col(frame, "role").astype(str)
    m0 = frame[role == "M0"].copy()
    if m0.empty:
        return pd.DataFrame()
    for name in PREDICATE_COLUMNS:
        if name not in m0.columns:
            m0[name] = np.nan
    m0["__neutral"] = m0["neutral_formula"].fillna("").astype(str)
    m0["__adduct"] = m0["adduct"].fillna("").astype(str)
    # an acid-cluster row (ACID_CLUSTER_ADDUCTS) and a record-made row (levels.records) are levelled ion-only
    m0["__ion_only"] = (is_ion_only(m0) | is_acid_cluster(m0) | _REC.record_origin(m0)).to_numpy()
    alien = {(str(n), str(a)) for n, a in (alien or set())}
    m0["__alien"] = [k in alien for k in zip(m0["__neutral"], m0["__adduct"])] if alien else False
    # the per-neutral facts (second channel, acid branch) are read over the
    # REGULAR rows only: an ion-only row is the parent's own composition on
    # another adduct and must not count as a second channel for it (nor a 14N
    # nitrate line rule K could not tie to its neutral's 15N cluster)
    regular = m0[~m0["__ion_only"] & ~m0["__alien"]]

    # satellites (C11+c): each child hangs off the M0 with peak_id ==
    # parent_peak_id in the same file and counts only where it sits at its
    # label's exact spacing from the COMMITTED parent line (the window
    # max(1 ppm, 4 sigma(h)) self-fitted on the source's '13C' children, pcal,
    # N1; 'M+n' exempt); a kept line is in band when its height ratio is 0.5-2x
    # its count-aware expectation relative to that line. A dropped child is
    # dropped for every fact. The isotopologues list answers the same question
    # (`_judge_children`, chem/isotopes.judge_source).
    satellite = HALOGEN_SATELLITE.get(halogen) if halogen else None
    line_facts, list_ok = _judge_children(frame, role, m0, satellite=satellite, resolution=resolution,
                                          per_file=per_file)

    # per-neutral facts over the whole source (regular rows: see above)
    channels = regular.assign(__ch=regular["__adduct"].map(lambda a: (fold or {}).get(a, a))) \
        .groupby("__neutral")["__ch"].nunique()
    adduct_sets = regular.groupby("__neutral")["__adduct"].agg(lambda s: set(s))

    methods = m0["method"].astype(str)
    m0["__known"] = methods.where(methods.str.startswith("known:")).str[6:]
    m0["__iso_list"] = list_ok
    m0["__tied"] = m0["tied"].map(truthy)
    m0["__below"] = m0["below_assignability"].map(truthy)
    m0["__lead"] = m0["tentative_lead"].map(truthy)
    m0["__flagged"] = m0["__below"] | m0["__lead"]
    m0["__lead_by"] = m0["lead_by"].map(lead_setters)
    m0["__lowconf"] = m0["confidence"].map(first_word).isin(LOW_CONFIDENCE)
    m0["__fl_held"] = ladder_held(m0)
    m0["__deg"] = pd.to_numeric(m0["degeneracy_density"], errors="coerce")
    m0["__sat"] = m0["degeneracy_note"].astype(str).str.contains("MASS-SATURATED", regex=False)
    # a series step or ladder anchor, unless the tier stage withheld its credit
    m0["__anchor"] = (m0["anchor_peak_id"].notna() | m0["series_unit"].notna()) & ~series_held(m0)
    m0["__res"] = m0["resolvability"].map(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() and str(v).strip().lower() != "nan" else "")
    m0["__mz"] = pd.to_numeric(m0["mz"], errors="coerce")
    m0["__height"] = pd.to_numeric(m0["height"], errors="coerce")
    m0["__ppm"] = pd.to_numeric(m0["ppm_error_cal"], errors="coerce")
    m0["__occ"] = pd.to_numeric(m0["occurrence"], errors="coerce")
    # rule H: the adducts each neutral commits on an UNFLAGGED regular row -- the
    # only channels a lifted pair's second channel / acid branch may come from
    lift = {(str(n), str(a)): dict(v or {}) for (n, a), v in (lift or {}).items()}
    clean = m0[~m0["__ion_only"] & ~m0["__alien"] & ~m0["__flagged"]] if lift else m0.iloc[:0]
    clean_adducts = clean.groupby("__neutral")["__adduct"].agg(lambda s: set(s)) if len(clean) else {}

    rows = []
    for (neutral, adduct), g in m0.groupby(["__neutral", "__adduct"], sort=True):
        key = (neutral, adduct)
        lines = line_facts.get(key) or _NO_LINES
        carbon_ev = lines["carbon"]
        ion = str(g["ion_formula"].iloc[0])
        own = lines["lined"] & neutral_elements(neutral, ion)
        known = g["__known"].dropna()
        seen = {v for v in g["__res"] if v}
        ion_only = bool(g["__ion_only"].any())
        outside = ion_only or bool(np.any(g["__alien"]))
        aset = set() if outside else adduct_sets.get(neutral, set())
        chan2 = (not outside) and int(channels.get(neutral, 0)) >= 2
        anchor = (not ion_only) and bool(g["__anchor"].any())
        # rule H (C11+b): a lock lifts the pair's lead where every lead row's
        # setter is one the lock answers and no row is below assignability; the
        # axes the flagged rows alone gave (anchor, a second channel, the acid
        # branch) go with the flag -- the lifted pair's own rows still give its
        # siblings what they gave before
        spec = lift.get(key)
        lifted = (spec is not None and not outside and not bool(g["__below"].any()) and bool(g["__lead"].any())
                  and all(lead_liftable(s, spec.get("budget_ok", False))
                          for s in g.loc[g["__lead"], "__lead_by"]))
        if lifted:
            chans = {adduct} | set(clean_adducts.get(neutral, set()))
            chan2 = len({(fold or {}).get(x, x) for x in chans}) >= 2
            aset = chans
            anchor = bool((g["__anchor"] & ~g["__flagged"]).any())
        rows.append(dict(
            neutral_formula=neutral, adduct=adduct,
            ion=ion,
            mz=float(g["__mz"].median()) if g["__mz"].notna().any() else np.nan,
            height=float(g["__height"].median()) if g["__height"].notna().any() else np.nan,
            ppm=float(g["__ppm"].median()) if g["__ppm"].notna().any() else np.nan,
            occurrence=float(g["__occ"].median()) if g["__occ"].notna().any() else np.nan,
            tier="Assigned" if (g["tier"].astype(str) == "Assigned").any() else "Candidate",
            known_fam=str(known.iloc[0]) if len(known) else "",
            # the lifted pair's isotope axis is the lock
            iso=lifted or lines["iso"] or bool(g["__iso_list"].any()),
            multiline=len(own) >= 2,
            multiline_elements="|".join(sorted(own)),
            # every element an in-band line names, the adduct's included (a TOF vote's heavy line)
            lined_elements="|".join(sorted(lines["lined"])),
            carbon_ev=carbon_ev,
            chan2=chan2,
            anchor=anchor,
            branch=bool(aset & BARE_ADDUCTS) and bool(aset & CLUSTER_ADDUCTS),
            # the sole satellite is the reagent halogen's -- every kept line
            # naming a heavy atom names only its heavy isotope, none adds 13C,
            # none is a line only the ion's full halogen count makes (D4) --
            # and the reagent put that halogen on the ion: the ION carries more
            # of it than the neutral (C11+a; the Br-free hold released by
            # C11+c); a lifted pair's lock is a line of its own
            reagent_only_iso=(not ion_only) and not lifted and lines["reagent_only"]
            and carries_reagent(neutral, adduct, ion, halogen),
            ion_only=ion_only,
            iso_labels="|".join(sorted(lines["labels"])),
            tied=bool(g["__tied"].all()),
            below=bool(g["__below"].any()),
            # C19(c): any row a tentative lead (unsupported, not contradicted);
            # rule H (C11+b): False where a halogen lock lifts it
            lead=bool(g["__lead"].any()) and not lifted,
            lead_lift=lifted,
            lock_note=str(spec.get("note", "") or "") if lifted else "",
            lowconf=bool(g["__lowconf"].all()),
            # its fluorine rests on a lifted, not full, CF2 ladder in some file (the 5a ceiling)
            f_ladder_lift=bool(g["__fl_held"].any()),
            degeneracy=float(g["__deg"].median()) if g["__deg"].notna().any() else np.nan,
            saturated=bool(g["__sat"].any()),
            # resolvability is measured on the trace-first path only; a source
            # that never measured it is not penalised for it
            res_ok=(not seen) or bool(seen & RESOLVED),
            resolvability="|".join(sorted(seen)),
            n_files=int(g["__file"].nunique()),
            reagent_halogen=halogen or "",
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# the decision table
# ---------------------------------------------------------------------------
def _decide(r) -> tuple[str, str]:
    """The merge vote's PRIVATE class decision (the decision peaky used before
    the evidence scale; its letters are never shown, `vote_classes` folds them
    to 0 / 1 / 2 -- docs/EVIDENCE_LEVELS.md §13): (private level, reason) for
    one pair-fact record (`_decide_held` adds the vote-cross hold)."""
    return _decide_held(r)[:2]


def _decide_held(r) -> tuple[str, str, str]:
    """(private level, reason, vote-cross hold) for one pair-fact record. Order
    matters: the first predicate that holds wins. The trunk codes 4c / 4d
    retired (scale 0.11.0): those readings read 4b -- the same vote class 1 -- held out
    of the --corroborate gate (`scale.VOTE_CROSS_HOLDS`), as their rank below
    4b held them before."""
    deg = r.degeneracy
    hard = []
    if r.tied:
        hard.append("near-tie broken by the arbiter")
    if r.below or getattr(r, "lead", False):
        # C19(c) split the old flag in two; a lead is still hard and still reads
        # "below assignability", so no level and no reason moved with the split.
        # On the pooled batch a halogen lock (rule H, C11+b) lifts a lead: `lead`
        # reads False there and the pair levels on its other inputs.
        hard.append("below assignability")
    if r.lowconf:
        hard.append("engine confidence Low/Suspect")
    if getattr(r, "label_veto", False):
        # rule K (C18): the 14N twin of a labelled cluster is absent where the
        # reagent's own impurity puts it, or a 14N line has no 15N partner or
        # runs above its cluster share -- the cluster reading is refuted
        note = getattr(r, "label_note", "") or ""
        hard.append("the reagent's two isotopologues refute the cluster reading" + (f" ({note})" if note else ""))
    if getattr(r, "iso_veto", False):
        # C11+ (batch/iso_checks.py): the batch's time series refutes the
        # formula's own isotope claim -- its 13C carbon count, a required heavy
        # line absent, or a heavy line too high for it
        note = getattr(r, "iso_note", "") or ""
        hard.append("an isotope check refutes the formula" + (f" ({note})" if note else ""))
    if hard:
        return "5b", "5b: " + "; ".join(hard), ""
    if r.ion_only:
        # the composition is pinned by exact mass; its own 13C line pins the ion
        # (4d: ion pinned, neutral not -- the same rung the reagent-halogen case
        # reaches by the other route); without one it is exact mass only
        if r.iso:
            return ("4b", "4b: ion-only channel, composition pinned by exact mass + 13C; process open (ion pinned "
                    "only: no --corroborate sighting)", SCALE.VOTE_CROSS_HOLD_ION_PINNED)
        return "5a", "5a: ion-only channel, exact mass only; process open", ""
    degenerate = bool(r.saturated) or (pd.notna(deg) and deg >= 3)
    if degenerate and r.n_axes == 0:
        what = "mass-saturated window" if r.saturated else f"{deg:g} plausible ions in the window"
        return "5b", f"5b: mass-degenerate ({what}) and no axis", ""
    fam = r.known_fam
    n_struct = r.n_plausible_structures
    if fam:
        if family_scope(fam) == "compound":
            if pd.notna(n_struct) and int(n_struct) == 1:
                return "2b", f"2b: curated identity ({fam}) on a one-structure formula", ""
            why = (f"{int(n_struct)} plausible structures" if pd.notna(n_struct)
                   else "formula not in the isomer space")
            return "3a", f"3a: curated identity ({fam}), {why}", ""
        return "3a", f"3a: curated class ({fam}), isomers open", ""
    if r.branch:
        return "3b", "3b: acid branch, the same neutral seen deprotonated and clustered", ""
    held = " + ".join(a for a in _AXES if getattr(r, a))
    if r.n_axes == 0:
        unique = pd.notna(deg) and deg <= 1
        if unique and r.res_ok:
            res = r.resolvability if r.resolvability else "resolvability not measured"
            return ("4b", f"4b: {deg:g} plausible ion in the window, {res}, no axis (exact mass only: no "
                    "--corroborate sighting)", SCALE.VOTE_CROSS_HOLD_EXACT_MASS)
        why = []
        if pd.isna(deg):
            why.append("degeneracy not measured")
        elif deg > 1:
            why.append(f"{deg:g} plausible ions in the window")
        if not r.res_ok:
            why.append(f"peak {r.resolvability}")
        return "5a", "5a: exact mass only, no axis" + (f" ({'; '.join(why)})" if why else ""), ""
    if not r.neutral_backed and r.reagent_only_iso:
        sat = HALOGEN_SATELLITE.get(r.reagent_halogen) or "halogen"
        return ("4b", f"4b: only the reagent {sat} satellite, the ion is pinned, the neutral is not (ion pinned "
                "only: no --corroborate sighting)", SCALE.VOTE_CROSS_HOLD_ION_PINNED)
    if r.n_axes >= 2 and r.cross:
        els = getattr(r, "multiline_elements", "") or ""
        outside = ("corroborated by the other source" if r.corroborated
                   else f"isotope lines of two of the neutral's elements ({els.replace('|', ', ')})"
                   if els else "isotope lines of two of the neutral's elements")
        return "4a", f"4a: {held}, {outside}", ""
    if getattr(r, "upair", False):
        # row 9' (rule U): the profile's neutral pair -- the bare and the cluster
        # ion at exact mass, co-varying, clean, N-free CHO -- establishes the
        # neutral as the acid branch does; the formula needs its own support
        unique = pd.notna(deg) and deg <= 1
        if r.iso:
            return "4a", f"4a: {held}, the neutral pair establishes the neutral (upair), formula by isotope", ""
        if unique and r.res_ok:
            return "4a", (f"4a: {held}, the neutral pair establishes the neutral (upair), "
                          f"formula unique on a resolved peak"), ""
    if r.n_axes >= 2:
        return "4b", f"4b: {held}, none outside the channel's chemistry", ""
    return "4b", f"4b: one corroboration ({held})", ""


def _axes_string(r, *, with_files: bool) -> str:
    parts = [a for a in _AXES if getattr(r, a)]
    if r.multiline:
        parts.append("multiline")
    if r.carbon_ev:
        parts.append("carbon")
    if r.branch:
        parts.append("branch")
    if r.reagent_only_iso:
        parts.append("reagent_only_iso")
    if r.ion_only:
        parts.append("ion_only")
    if getattr(r, "upair", False):
        parts.append("upair")
    if getattr(r, "label_untie", False):
        parts.append("label_untie")
    if getattr(r, "label_veto", False):
        parts.append("label_veto")
    if getattr(r, "iso_veto", False):
        parts.append("iso_veto")
    if getattr(r, "lead_lift", False):
        parts.append("lead_lift")
    if r.known_fam:
        parts.append(f"known:{r.known_fam}")
    if with_files:
        parts.append(f"files:{int(r.n_files)}")
    return "|".join(parts)


def _level_pairs(frames: dict, *, cross=None, isomer_space=None, with_files: bool = False,
                 upair=None, label=None, iso=None, resolution=None, per_file: bool = False,
                 halogen=DETECT_HALOGEN) -> pd.DataFrame:
    """Level every (neutral, adduct) pair of the frames pooled as ONE source.
    `upair`: the neutrals whose declared neutral pair holds (rule U, measured by
    batch/neutral_pairs.py on the batch time series; pooled only). `label`: the
    labelled-nitrate twin facts of rule K (batch/label_twins.facts; pooled only):
    {'untie': {(n, a)} whose arbiter tie the 15N sibling breaks, 'veto': {(n, a):
    note} the reagent's isotopologues refute, 'alien': {(n, a)} 14N lines kept out
    of their neutral's pools}; given, the 14N and 15N nitrate clusters of one
    neutral also count as one channel. `iso`: the isotope checks (C11+,
    batch/iso_checks.facts; pooled only): {'veto': {(n, a): note}, 'lock': {(n,
    a): fact}} -- a vetoed pair is hard 5b and, like rule K's alien lines, leaves
    its neutral's chan2 / branch pools in both directions; a locked pair (rule
    H, C11+b) whose lead the lock answers is lifted (`_measure`), unless a check
    or rule K refutes the reading. `resolution`: the source's width model (the
    isotope children's committed-line tolerance and 'M+n' window, C11+c);
    `per_file`: the frames are one file levelled inside its run. `halogen`: the
    reagent halogen (`channel_halogen` of the run's declared channels, C43);
    the default names it from the committed cluster adducts instead."""
    from peaky.batch import slices as _SL
    parts = []
    for src, frame in frames.items():
        f = frame.copy()
        # a time slice of a long file (batch/slices.py) is its FILE: it adds evidence to the file's
        # readings, never a second file (the coverage rule)
        f["__file"] = str(_SL.parse_virtual_id(str(src))[0]) if _SL.is_virtual_id(str(src)) else str(src)
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["neutral_formula", "adduct", *_SERIES_COLUMNS])
    frame = pd.concat(parts, ignore_index=True, sort=False)
    role = _col(frame, "role").astype(str)
    if halogen == DETECT_HALOGEN:
        halogen = detect_reagent_halogen(frame[role == "M0"])
    label = label or None
    iso_veto = {(str(n), str(a)): str(v or "") for (n, a), v in (((iso or {}).get("veto")) or {}).items()}
    alien = set((label or {}).get("alien") or set()) | set(iso_veto)
    # rule H (C11+b): the halogen locks lift a lead -- never on a reading a check
    # or rule K refutes (the vetoes outrank the lift; an alien pair is outside)
    label_veto = {(str(n), str(a)) for n, a in ((label or {}).get("veto") or {})}
    lift = {(str(n), str(a)): dict(v or {}) for (n, a), v in (((iso or {}).get("lock")) or {}).items()
            if (str(n), str(a)) not in iso_veto and (str(n), str(a)) not in label_veto}
    facts = _measure(frame, halogen=halogen, alien=alien or None, fold=LABEL_FOLD if label else None,
                     lift=lift or None, resolution=resolution, per_file=per_file)
    if facts.empty:
        return pd.DataFrame(columns=["neutral_formula", "adduct", *_SERIES_COLUMNS])
    cross = {str(x) for x in (cross or set())}
    structures = _structures(isomer_space)
    # an ion-only row is never corroborated: its neutral is the parent's, and a
    # source that holds it is not a second independent sighting of that neutral
    facts["corroborated"] = facts["neutral_formula"].isin(cross) & ~facts["ion_only"]
    # the neutral pair is a fact about the neutral, never an axis and never in
    # `cross`; like chan2 it never lands on an ion-only pair
    upair = {str(x) for x in (upair or set())}
    facts["upair"] = facts["neutral_formula"].isin(upair) & ~facts["ion_only"]
    # rule K: facts about one reading (a pair), never an axis, never in `cross`;
    # the untie clears the arbiter's tie only where the pair is tied at all
    keys = list(zip(facts["neutral_formula"].astype(str), facts["adduct"].astype(str)))
    untie = {(str(n), str(a)) for n, a in ((label or {}).get("untie") or set())}
    facts["label_untie"] = pd.Series([k in untie for k in keys], index=facts.index, dtype=bool) \
        & facts["tied"] & ~facts["ion_only"]
    facts.loc[facts["label_untie"], "tied"] = False
    veto = {(str(n), str(a)): str(v or "") for (n, a), v in ((label or {}).get("veto") or {}).items()}
    facts["label_veto"] = pd.Series([k in veto for k in keys], index=facts.index, dtype=bool) & ~facts["ion_only"]
    facts["label_note"] = [veto.get(k, "") if v else "" for k, v in zip(keys, facts["label_veto"])]
    # C11+: the isotope checks refute a formula -- a fact about one reading
    # (a pair), never an axis, never in `cross`; unlike rule K it reaches an
    # ion-only pair too (a refuted composition is refuted on any channel)
    facts["iso_veto"] = pd.Series([k in iso_veto for k in keys], index=facts.index, dtype=bool)
    facts["iso_note"] = [iso_veto.get(k, "") if v else "" for k, v in zip(keys, facts["iso_veto"])]
    facts["n_axes"] = facts[list(_AXES)].sum(axis=1).astype(int)
    facts["cross"] = facts["corroborated"] | facts["multiline"] | facts["known_fam"].ne("")
    facts["neutral_backed"] = (facts["corroborated"] | facts["chan2"] | facts["anchor"]
                               | facts["known_fam"].ne("") | facts["carbon_ev"])
    facts["n_plausible_structures"] = pd.array(
        [structures.get(f, pd.NA) for f in facts["neutral_formula"]], dtype="Int64")
    decided = [_decide_held(r) for r in facts.itertuples(index=False)]
    facts["evidence_level"] = [d[0] for d in decided]
    facts["level_reason"] = [d[1] for d in decided]
    facts["vote_cross_hold"] = [d[2] for d in decided]
    facts["evidence_axes"] = [_axes_string(r, with_files=with_files) for r in facts.itertuples(index=False)]
    facts["claim"] = facts["evidence_level"].map(_series_claim)
    return facts


# ---------------------------------------------------------------------------
# the merge vote's class: the private decision per file
# ---------------------------------------------------------------------------
def _series_levels(ledger: pd.DataFrame, *, isomer_space=None, cross=None, resolution=None,
                   halogen=DETECT_HALOGEN, extra: tuple = ()) -> pd.DataFrame:
    """Pure: one row per M0 row of `ledger` (index = the ledger's index) with
    `peak_id` and the private decision's five columns (`_SERIES_COLUMNS`),
    the file levelled alone (``per_file=True``). `cross` = the --corroborate
    cross set (`vote_cross_neutrals`); `resolution` = the run's width model;
    `halogen` = the reagent halogen (`channel_halogen`, C43; the default counts
    the committed clusters); `extra` = further fact columns to carry (the TOF
    vote's `lined_elements`)."""
    role = _col(ledger, "role").astype(str)
    m0 = ledger[role == "M0"]
    empty = pd.DataFrame({"peak_id": pd.Series(dtype=object),
                          "evidence_level": pd.Series(dtype=object),
                          "evidence_axes": pd.Series(dtype=object),
                          "level_reason": pd.Series(dtype=object),
                          "n_plausible_structures": pd.Series(dtype="Int64"),
                          "claim": pd.Series(dtype=object),
                          **{c: pd.Series(dtype=object) for c in extra}})
    if m0.empty:
        return empty
    pairs = _level_pairs({"": ledger}, cross=cross, isomer_space=isomer_space, with_files=False,
                         resolution=resolution, per_file=True, halogen=halogen)
    if pairs.empty:
        return empty
    key = pd.DataFrame({
        "peak_id": m0["peak_id"].values,
        "neutral_formula": _col(m0, "neutral_formula").fillna("").astype(str).values,
        "adduct": _col(m0, "adduct").fillna("").astype(str).values,
    }, index=m0.index)
    out = key.merge(pairs[["neutral_formula", "adduct", *_SERIES_COLUMNS, *extra]],
                    on=["neutral_formula", "adduct"], how="left")
    out.index = m0.index
    out["n_plausible_structures"] = out["n_plausible_structures"].astype("Int64")
    out["claim"] = out["evidence_level"].map(_series_claim)
    return out[["peak_id", *_SERIES_COLUMNS, *extra]]


def _vote_class_of(level, axes) -> int:
    """The vote class of one private (level, axes) reading: 2 when the level
    says the neutral is established (2b / 3a / 3b / 4a) or the axes hold the
    --corroborate source's agreement (`corroborated`: the source pins the
    neutral on its own, this reading at any level); 1 when the formula or the
    ion is confirmed (4b, held or not; a legacy 4c / 4d reads as the held 4b it
    became, `scale.legacy_trunk`); 0 otherwise (5a, 5b, no level)."""
    lv = SCALE.legacy_trunk(level)[0]
    ax = "" if axes is None or (not isinstance(axes, str) and pd.isna(axes)) else str(axes)
    if lv in _VOTE_GOOD or "corroborated" in ax.split("|"):
        return 2
    if lv in _VOTE_MID:
        return 1
    return 0


def _tof_vote_class_of(level, axes, lined) -> int:
    """The vote class of one private reading on a TOF-class source (`_VOTE_TOF_GOOD`, `TOF_VOTE_ELEMENTS`):
    2 a curated identity or the --corroborate source's agreement, 1 an in-band 37Cl / 81Br line, else 0;
    a refuted reading (5b) or one with no level is 0."""
    lv = SCALE.legacy_trunk(level)[0]
    if lv in ("", "5b"):
        return 0
    ax = "" if axes is None or (not isinstance(axes, str) and pd.isna(axes)) else str(axes)
    if lv in _VOTE_TOF_GOOD or "corroborated" in ax.split("|"):
        return 2
    el = "" if lined is None or (not isinstance(lined, str) and pd.isna(lined)) else str(lined)
    return 1 if set(el.split("|")) & TOF_VOTE_ELEMENTS else 0


def vote_classes(trim_frame: pd.DataFrame, *, cross=None, resolution=None, isomer_space=None,
                 halogen=DETECT_HALOGEN) -> pd.Series:
    """The merge vote's evidence class (0 / 1 / 2, see `VOTE_CLASS_TEXT`) of
    every M0 row of one file's ledger (`trim(ledger)` or the full ledger:
    the same answer), indexed like those rows. `cross` = the --corroborate
    cross set (`vote_cross_neutrals`), `resolution` = the batch's width model,
    `halogen` = the reagent halogen the file's own run read (`channel_halogen` of
    its declared channels, C43; the default counts the committed clusters).
    Private to the vote: never written to a ledger, never a level. On a
    TOF-class width model the class reads only what a TOF resolves
    (`_tof_vote_class_of`)."""
    tof = instrument(resolution)[0] == "tof"
    lv = _series_levels(trim_frame, isomer_space=isomer_space, cross={str(x) for x in (cross or set())},
                        resolution=resolution, halogen=halogen, extra=("lined_elements",) if tof else ())
    if lv.empty:
        return pd.Series([], dtype="int64")
    if tof:
        return pd.Series([_tof_vote_class_of(a, b, c) for a, b, c in
                          zip(lv["evidence_level"], lv["evidence_axes"], lv["lined_elements"])],
                         index=lv.index, dtype="int64")
    return pd.Series([_vote_class_of(a, b) for a, b in zip(lv["evidence_level"], lv["evidence_axes"])],
                     index=lv.index, dtype="int64")


def _n_pairs(ledger: pd.DataFrame) -> int:
    role = _col(ledger, "role").astype(str)
    m0 = ledger[role == "M0"]
    if m0.empty:
        return 0
    return int(pd.DataFrame({"n": _col(m0, "neutral_formula").fillna("").astype(str),
                             "a": _col(m0, "adduct").fillna("").astype(str)}).drop_duplicates().shape[0])


def _series_pooled(per_file: dict, *, cross=None, isomer_space=None, upair=None, label=None,
                   iso=None, resolution=None, halogen=DETECT_HALOGEN) -> pd.DataFrame:
    """The private decision over a batch's per-file ledgers ({label: frame})
    pooled as ONE source (the --corroborate cross set's own levels)."""
    return _level_pairs(dict(per_file), cross=cross, isomer_space=isomer_space, with_files=True, upair=upair,
                        label=label, iso=iso, resolution=resolution, halogen=halogen)


def trim(ledger: pd.DataFrame) -> pd.DataFrame:
    """The M0 + isotope rows and the predicate columns of a ledger -- what the
    batch checks (iso_checks, label_twins, neutral_pairs) and the vote class
    read per file (the rest of the ledger is on disk) -- plus the SERIES_HELD
    flag where a row's tier_reason carries the series hold's mark."""
    role = _col(ledger, "role").astype(str)
    keep = ledger[role.isin(["M0", "iso_child"])]
    out = keep[[c for c in PREDICATE_COLUMNS if c in keep.columns]].copy()
    held = series_held(keep)
    if held.any():
        out[SERIES_HELD] = held.to_numpy()
    lad = ladder_held(keep)
    if lad.any():
        out[LADDER_HELD] = lad.to_numpy()
    return out


# ---------------------------------------------------------------------------
# --corroborate sources: the vote's cross set
# ---------------------------------------------------------------------------
def resolve_source(path: str) -> tuple[str, list[str]]:
    """(label, ledger csv paths) for a run dir (its per_file/*_ledger.csv, else
    merged_ledger.csv), an out-dir holding exactly one run, or a ledger CSV."""
    path = os.path.expanduser(str(path).rstrip("/"))
    if os.path.isfile(path):
        base = os.path.basename(path)
        return (base[:-4] if base.endswith(".csv") else base), [path]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"no such source: {path}")
    label = os.path.basename(path)
    per_file = sorted(glob.glob(os.path.join(path, "per_file", "*_ledger.csv")))
    if per_file:
        return label, per_file
    merged = os.path.join(path, "merged_ledger.csv")
    if os.path.isfile(merged):
        return label, [merged]
    inner = [d for d in sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(d)]
    runs = [d for d in inner if os.path.isdir(os.path.join(d, "per_file"))
            or os.path.isfile(os.path.join(d, "merged_ledger.csv"))]
    if len(runs) == 1:
        return resolve_source(runs[0])
    raise FileNotFoundError(f"no ledger under {path}")


#: The private level a --corroborate source must hold a neutral at, by its OWN
#: evidence, for its sighting to count for the vote: the formula confirmed by
#: an axis of the source's own -- 4b -- or better. Below that the source's grid
#: only ENUMERATED the same formula at a peak: two grids agreeing, not a second
#: sighting of the neutral. Measured on the same-air pair before the rule: of
#: 1521 neutrals the labelled-nitrate Orbitrap offered the TOF, 379 pass; of
#: 3728 the TOF offered the Orbitrap, 435, and of the TOF's 49 vote winners
#: lifted by the agreement alone, 28 rested on an Orbitrap mass-only reading.
_VOTE_CROSS_MAX_LEVEL = SCALE.TRUNK_VOTE_CROSS_MAX_LEVEL
_AXES_OWN = frozenset(a for a in _AXES if a != "corroborated")


def _rank(level) -> int:
    return _SERIES_ORDER.index(level) if level in _SERIES_ORDER else len(_SERIES_ORDER)


def _gate_rank(level, hold) -> float:
    """The --corroborate gate's rank of a private reading: its code's rank, a held 4b half a rung below 4b (where
    the retired 4c / 4d ranked: above 5a, below 4b)."""
    return _rank(level) + (0.5 if hold else 0.0)


def _cross_offered(level, hold, max_level: str = _VOTE_CROSS_MAX_LEVEL) -> bool:
    """Whether a private reading (level, vote-cross hold) is one a --corroborate source offers at `max_level`: its
    gate rank is `max_level`'s or better. A held 4b (`scale.VOTE_CROSS_HOLDS`) is not offered at 4b, as the retired
    4c / 4d were not; a legacy stored 4c / 4d reads as that held 4b (`scale.legacy_trunk`). `max_level` must be a
    code of the private decision (`scale.TRUNK_ORDER`)."""
    if max_level not in _SERIES_ORDER:
        raise ValueError(f"max_level {max_level!r} is not a code of the private decision {_SERIES_ORDER}")
    lv, legacy_hold = SCALE.legacy_trunk(level)
    h = "" if hold is None or (not isinstance(hold, str) and pd.isna(hold)) else str(hold)
    return _gate_rank(lv, h or legacy_hold) <= _rank(max_level)


def _stored_own_good(level, axes, max_level: str) -> bool:
    """A merged ledger's stored private level read WITHOUT its own `corroborated`
    axis (a merged row carries no predicate column to re-level it from): good
    when the level is `max_level` or better (`_cross_offered`; a stored 4c / 4d
    is the held 4b it became) and it still holds an axis of its own once
    `corroborated` is taken away."""
    if not _cross_offered(level, "", max_level):
        return False
    parts = set(str(axes).split("|")) if pd.notna(axes) else set()
    if "corroborated" not in parts:
        return True
    own = parts & _AXES_OWN
    if not own or (own == {"iso"} and "reagent_only_iso" in parts):
        return False
    return True


#: the strict cross set's tier: the partner run's merged ledger must hold the row that backs the neutral at this tier
CROSS_STRICT_TIER = "Assigned"
#: the merged ledger column that records a curated-list identity on a row, as the levels write it
#: (levels.decide.records -> levels.lists.ListHits.context): the matching entries '; '-joined, each
#: 'reflist:<list id>[ = <name>]' or 'registry:<family>[ = <name>]' (a named entry with ' = <name>', a class entry
#: without). Read from the partner's MERGED ledger only, never from a per-file private level. The route trusts the
#: cell as the partner run wrote it: a counted entry on a row backs that row's neutral, whatever name it carries
CROSS_STRICT_CURATED_COLUMN = "context"
#: the entry kinds of `CROSS_STRICT_CURATED_COLUMN` that are a curated-list identity
CROSS_STRICT_CURATED_PREFIXES = ("reflist:", "registry:")
_CURATED_SPLIT = re.compile(r";\s*(?=(?:reflist|registry)\s*:)", re.IGNORECASE)
#: an entry id's kind, case and blanks folded ('Registry :' reads as 'registry:')
_CURATED_KIND = re.compile(r"^(reflist|registry)\s*:", re.IGNORECASE)


def curated_entries(cell) -> list[str]:
    """The curated-list entries (`CROSS_STRICT_CURATED_PREFIXES`, the kind matched with case and blanks folded) of
    one merged `context` cell, in order ([] for a blank cell or one with no such entry). A name may itself hold
    '; ': the cell is split only before an entry id."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return []
    parts = [p.strip() for p in _CURATED_SPLIT.split(str(cell))]
    return [p for p in parts if _CURATED_KIND.match(p)]


#: merged evidence levels whose row never backs a neutral through the curated route (the row may still carry a
#: line): 'reagent' -- the row is the reagent's own species, its list entry says nothing about the sample; 'NA' --
#: not assessed on the partner's instrument class: the row has no level of its own
CROSS_STRICT_CURATED_LEVEL_EXCLUDED = ("reagent", "NA")


def _strict_level_code(level) -> str:
    """The trunk code of a merged evidence_level cell as the strict cross set reads it (`SCALE.legacy_trunk`), with
    case and surrounding blanks folded ('5B' reads 5b, ' Reagent ' reads reagent, 'na' reads NA); '' when blank."""
    if _blank(level):
        return ""
    s = str(level).strip()
    return SCALE.legacy_trunk("NA" if s.casefold() == "na" else s.lower())[0]


#: KNOWN_FAMILY_SCOPE with the family names case-folded (a registry entry's family is matched case-folded)
_FAMILY_SCOPE_FOLDED = {str(k).casefold(): v for k, v in KNOWN_FAMILY_SCOPE.items()}


def _curated_hit(entry) -> dict | None:
    """One curated-list entry (`curated_entries`) as the levels' list hit it was written from (levels.lists
    ListHits.context: '<id> = <name>' for a named hit, '<id>' for a class hit), or None for no such entry. The
    entry kind and a registry family are read with case and blanks folded; a registry entry is named only when
    its family is of compound scope (`family_scope`: a class family, or one this release does not know, is a
    class tag whatever is written after it -- the levels write a class family's entries without a name)."""
    s = "" if entry is None else str(entry).strip()
    m = _CURATED_KIND.match(s)
    if not m:
        return None
    kind = m.group(1).casefold()
    lid, sep, name = s[m.end():].partition(" = ")
    name = name.strip() if sep else ""
    body = lid.strip()
    if kind == "registry":
        body = body.casefold()
        if _FAMILY_SCOPE_FOLDED.get(body, "class") != "compound":
            name = ""
    return {"id": f"{kind}:{body}", "named": bool(name), "kind": "named" if name else "class", "name": name}


def curated_lift_filter(roles=None):
    """The predicate the strict route counts a curated-list entry by: the levels' own listed-token rule
    (levels.decide._lift_hit_filter -- a NAMED entry of an active `lift`-role source: a 'registry:' entry while the
    registry source lifts, a 'reflist:' entry whose snapshot maps to exactly one active lift source; never a class
    entry, never a count / record / unmapped list) AND a name that is not one of the registry's generic labels
    (lists.universe.build.REGISTRY_GENERIC_LABELS: they count, never lift; matched case-folded). `roles`: the universe
    roles the partner run recorded (default: the roles in force)."""
    from types import SimpleNamespace

    from peaky.assignment.levels import decide as _DC
    from peaky.lists.universe.build import REGISTRY_CLASS_FAMILIES, REGISTRY_GENERIC_LABELS
    lift = _DC._lift_hit_filter(SimpleNamespace(level_options={}, roles=roles) if roles is not None else None)
    generic = {str(x).strip().casefold() for x in REGISTRY_GENERIC_LABELS}
    classes = {f"registry:{x}" for x in REGISTRY_CLASS_FAMILIES}

    def ok(entry) -> bool:
        h = _curated_hit(entry)
        if h is None or not h["named"] or h["id"] in classes or h["name"].casefold() in generic:
            return False
        return bool(lift(h))
    return ok


def curated_identity(entry, ok=None) -> str | None:
    """'named' when one curated-list entry counts as a curated identity on the strict route (`curated_lift_filter`,
    or the predicate `ok` built from it), else None: a class entry (a formula-only tag, whatever its family), a
    generic registry label, an entry of a count / record / unmapped list."""
    ok = ok or curated_lift_filter()
    return "named" if ok(entry) else None


def curated_identities(cell, ok=None) -> list[str]:
    """The entries of one merged `context` cell that count as a curated-list identity, each written
    '<entry> (named)' (`curated_identity`), in order; [] when none counts."""
    ok = ok or curated_lift_filter()
    return [f"{e} (named)" for e in curated_entries(cell) if ok(e)]


#: where the strict cross set reads the tier: "row" (default) -- the merged row that carries the neutral's own line
#: or curated-list identity must itself be Assigned; "neutral" -- the line may sit on any pair of the neutral while
#: the merged ledger holds it Assigned on some adduct (a curated-list identity still needs its own row Assigned)
CROSS_STRICT_SCOPES = ("row", "neutral")
CROSS_STRICT_SCOPE_DEFAULT = "row"


#: a stored ion the strict cross set reads as a formula: element tokens (a caret isotope allowed), then the sign
_SIGNED_ION_FORMULA = re.compile(r"^(?:\^?[A-Z][a-z]?\d*)+\.?[+-]$")


def _strict_ion_atoms(neutral, adduct, ion) -> dict | None:
    """The ION's element counts as the strict cross set reads them: the stored ion when it carries a charge sign,
    else neutral + adduct by the adduct grammar; None when neither can be read (no signed ion and an adduct the
    grammar cannot read) -- never the neutral's own atoms in the ion's place (`ion_composition` falls back to the
    unsigned string, which would make every element of the neutral a majority). A signed stored ion that is not a
    formula ('-', '??-', '[M+Br]-') reads as None too: its parse would hold too few atoms, and too few atoms of
    the ion read as the neutral's majority."""
    s = "" if ion is None or (not isinstance(ion, str) and pd.isna(ion)) else str(ion).strip()
    if s.endswith(("+", "-")):
        return C.parse_formula(s) if _SIGNED_ION_FORMULA.match(s) else None
    from peaky.assignment.tiers import _ion_counts
    return _ion_counts(str(neutral or ""), str(adduct or ""), labelled=True)


def _own_line_read(neutral, adduct, ion, lined, heavy) -> dict:
    """How the strict cross set reads each heavy vote element E (`TOF_VOTE_ELEMENTS`) of one pair's in-band lines
    (`lined`) that the NEUTRAL carries: {E: (kind, k, s)}, kind "majority" -- the neutral holds more than half of
    the ion's atoms of E; "beyond" -- a kept, in-band line substitutes k atoms of E, more than the s
    the reagent adduct supplies (the ion's atoms of E less the neutral's), so at least one substituted atom is the
    neutral's (`heavy`: `_pair_heavy_lines`); "reagent" -- neither: every line of E could be the reagent's;
    "unreadable" (k, s None) -- the ion's atoms cannot be read (`_strict_ion_atoms`: a stored ion without a charge
    sign and an adduct the grammar cannot read, or a signed stored ion that is not a formula) or hold fewer atoms
    of E than the neutral, so neither rule can be applied: never counted. The ion's atoms
    are read once, for both the majority and s: a stored ion WITH a charge sign decides; one without (the neutral,
    or none) reads as neutral + adduct. An element the neutral does not carry is not listed. The level is not read
    here."""
    el = "" if lined is None or (not isinstance(lined, str) and pd.isna(lined)) else str(lined)
    els = set(el.split("|")) & TOF_VOTE_ELEMENTS
    if not els:
        return {}
    own = C.parse_formula(str(neutral or ""))
    ion_n = _strict_ion_atoms(neutral, adduct, ion)
    out = {}
    for e in sorted(els):
        n_own = int(own.get(e, 0))
        if n_own <= 0:
            continue
        if ion_n is None or int(ion_n.get(e, 0)) < n_own:
            # an ion that holds fewer atoms of E than the neutral is no reading of this pair's ion
            out[e] = ("unreadable", int((heavy or {}).get(e, 0)), None)
            continue
        s = max(int(ion_n.get(e, 0)) - n_own, 0)
        k = int((heavy or {}).get(e, 0))
        if 2 * n_own > int(ion_n.get(e, 0)):
            out[e] = ("majority", k, s)
        elif k > s:
            out[e] = ("beyond", k, s)
        else:
            out[e] = ("reagent", k, s)
    return out


def _own_line_elements(level, read: dict) -> str:
    """The heavy vote elements (`TOF_VOTE_ELEMENTS`) whose in-band line counts as the NEUTRAL's on one pair
    (`_own_line_read`: the neutral holds more than half of the ion's atoms of the element, or a line substitutes
    more atoms of it than the reagent adduct supplies), joined by '|'; '' when the reading is refuted (5b) or has
    no level. A line the reagent could have made alone -- the reagent's 81Br on an [M+Br]- ion of a Br-free
    neutral, or the single 81Br line of a mono-bromo neutral's [M+Br]- ion (the reagent supplies one Br) --
    confirms the halogen the adduct put there, not the formula, so it is never such a line; nor is a line read on
    an ion whose atoms cannot be read ("unreadable")."""
    lv = SCALE.legacy_trunk(level)[0]
    if lv in ("", "5b"):
        return ""
    return "|".join(sorted(e for e, r in (read or {}).items() if r[0] in ("majority", "beyond")))


def _pair_heavy_lines(frames: dict, resolution) -> dict:
    """{(neutral, adduct): {E: the most heavy atoms of E (`TOF_VOTE_ELEMENTS`) a kept, in-band line carries}} over
    the frames ({label: per-file ledger, trimmed}) pooled as one source, the isotope children judged exactly as the
    pooled levels judge them (`_judge_children`). Read by the strict cross set only."""
    from peaky.batch import slices as _SL
    parts = []
    for src, frame in frames.items():
        f = frame.copy()
        f["__file"] = str(_SL.parse_virtual_id(str(src))[0]) if _SL.is_virtual_id(str(src)) else str(src)
        parts.append(f)
    if not parts:
        return {}
    frame = pd.concat(parts, ignore_index=True, sort=False)
    role = _col(frame, "role").astype(str)
    m0 = frame[role == "M0"].copy()
    if m0.empty:
        return {}
    for name in PREDICATE_COLUMNS:
        if name not in m0.columns:
            m0[name] = np.nan
    m0["__neutral"] = m0["neutral_formula"].fillna("").astype(str)
    m0["__adduct"] = m0["adduct"].fillna("").astype(str)
    out: dict = {}
    _judge_children(frame, role, m0, satellite=None, resolution=resolution, per_file=False, heavy=out)
    return out


#: the merged ledger columns the strict cross set cannot read a tier without. A ledger with these but no
#: evidence_level column -- or one blank on every Assigned row -- is read on its lines alone and recorded
#: ('merged_no_levels'): it shows no 5b row, so no curated-list identity can be counted as unrefuted either, and a
#: neutral the default rule holds by a curated per-file level is dropped as 'merged_no_levels'. A ledger with levels
#: but no `CROSS_STRICT_CURATED_COLUMN` is read on its lines and levels and recorded ('merged_no_context')
CROSS_STRICT_MERGED_COLUMNS = ("neutral_formula", "adduct", "tier")


def _blank(v) -> bool:
    return v is None or (not isinstance(v, str) and pd.isna(v)) or not str(v).strip()


def _merged_strict_view(merged: pd.DataFrame, tier: str = CROSS_STRICT_TIER, roles=None) -> dict:
    """What the strict cross set reads of a run's merged ledger (ion-only rows never count): `at_tier`
    {neutral: sorted adducts held at `tier`}, `rows` {(neutral, adduct)} held at `tier`, `curated`
    {neutral: sorted (adduct, curated-list identities '; '-joined)} of the rows held at `tier` whose
    `CROSS_STRICT_CURATED_COLUMN` carries a curated-list identity (`curated_identities`: a named entry the levels'
    listed-token rule counts -- an active lift-role source, not a generic registry label (`curated_lift_filter`,
    `roles` the partner's recorded universe roles, default the roles in force); a class entry never counts) and
    whose own evidence_level is not blank and not in `CROSS_STRICT_CURATED_LEVEL_EXCLUDED`, `listed_uncounted`
    {neutral: sorted adducts} of the unrefuted rows held at `tier` whose context carries a list entry that does not
    count there (a class tag, a generic, count-role or unmapped entry, a 'reagent' row, a row with no level of its
    own), and `refuted`
    {(neutral, adduct)} held at `tier` at the merged level 5b: such a pair never backs a neutral, under either scope
    (it is in none of the others), even when another row of the same pair is held at `tier` at another level -- one
    5b row vetoes the pair, its curated-list identity included. `no_levels`: the ledger has no evidence_level
    column, or that column is blank on every row held at `tier` (on every row when none is held there): no 5b row
    can be read, so no curated-list identity is counted;
    `no_context`: the ledger has no `CROSS_STRICT_CURATED_COLUMN` (no curated-list identity can be read)."""
    view: dict = {"at_tier": {}, "rows": set(), "curated": {}, "listed_uncounted": {}, "refuted": set(),
                  "no_levels": merged is not None and "evidence_level" not in merged.columns,
                  "no_context": merged is not None and CROSS_STRICT_CURATED_COLUMN not in merged.columns}
    if merged is None or not len(merged):
        return view
    lift_ok = curated_lift_filter(roles)
    m = merged[~is_ion_only(merged)]
    ok = (_col(m, "tier", "").fillna("").astype(str) == tier).to_numpy()
    # levels are read where they decide: on the rows held at `tier` (a Candidate or ion-only row's level shows no
    # 5b of an Assigned row); a ledger with no row at `tier` is judged on every row, as before
    lv_all = list(_col(merged, "evidence_level", ""))
    lv_at = [v for v, k in zip(_col(m, "evidence_level", ""), ok) if k]
    no_levels = view["no_levels"] or all(_blank(v) for v in (lv_at if lv_at else lv_all))
    view["no_levels"] = no_levels
    lvs = _col(m, "evidence_level", "")
    ctx = _col(m, CROSS_STRICT_CURATED_COLUMN, "")
    held: list = []
    for nf, ad, lv, cx, k in zip(_col(m, "neutral_formula", ""), _col(m, "adduct", ""), lvs, ctx, ok):
        if not k or pd.isna(nf) or not str(nf):
            continue
        nf, ad = str(nf), ("" if pd.isna(ad) else str(ad))
        code = _strict_level_code(lv)
        if code == "5b":
            view["refuted"].add((nf, ad))
        else:
            # a row backs through its context only with a level of its own that is not excluded
            # (`CROSS_STRICT_CURATED_LEVEL_EXCLUDED`); a blank own level shows no 5b, so it backs nothing
            backs = not no_levels and not _blank(lv) and code not in CROSS_STRICT_CURATED_LEVEL_EXCLUDED
            held.append((nf, ad, curated_identities(cx, lift_ok) if backs else [], bool(curated_entries(cx))))
    at: dict = {}
    cur: dict = {}
    unc: dict = {}
    for nf, ad, entries, listed in held:
        if (nf, ad) in view["refuted"]:
            continue
        at.setdefault(nf, set()).add(ad)
        view["rows"].add((nf, ad))
        if entries:
            cur.setdefault(nf, set()).add((ad, "; ".join(entries)))
        elif listed:
            unc.setdefault(nf, set()).add(ad)
    view["at_tier"] = {k: sorted(v) for k, v in at.items()}
    view["curated"] = {k: sorted(v) for k, v in cur.items()}
    view["listed_uncounted"] = {k: sorted(v) for k, v in unc.items()}
    return view


#: why the strict cross set leaves out a neutral the default set holds (batch_summary ... cross_set_strict.dropped),
#: in the order a record lists them; 'line_could_be_reagents' is a template filled per element (`reagent_supplies`)
CROSS_STRICT_DROP_REASONS = {
    "not_assigned": "not Assigned in the partner's merged ledger",
    "merged_refuted": "the Assigned merged row is refuted (5b)",
    "line_not_on_assigned_row": "own-element line not on an Assigned row (scope row)",
    "reagent_line_only": "reagent line only",
    "line_could_be_reagents": "line could be the reagent's (the reagent supplies {n} of {element})",
    "element_not_the_neutrals": "element not the neutral's",
    "refuted": "5b",
    "curated_per_file_only": "curated only per-file",
    "curated_entry_not_counted": ("the Assigned merged row's list entry does not count (a class tag, a generic, "
                                  "count-role or unmapped entry, the reagent or NA level, or no level of its own)"),
    "merged_no_levels": "no merged level to read (the merged ledger has no evidence_level column, or it is blank)",
    "merged_no_context": "no curated-list identity to read (the merged ledger has no context column)",
    "no_level": "the pair's line has no level to read",
    "ion_unreadable": ("the ion's atoms cannot be read for the element (an unsigned stored ion with an adduct the "
                       "grammar cannot read, a signed stored ion that is not a formula, or an ion holding fewer atoms "
                       "of the element than the neutral)"),
}


def cross_strict_reason_text(codes, supplies=None) -> str:
    """The `reason` text of a dropped record: the texts of `codes` (`CROSS_STRICT_DROP_REASONS`) '; '-joined, the
    reagent template once per element of `supplies` ({element: atoms the reagent supplies})."""
    out = []
    for c in codes:
        if c == "line_could_be_reagents":
            out.extend(CROSS_STRICT_DROP_REASONS[c].format(n=n, element=e) for e, n in sorted((supplies or {}).items()))
        else:
            out.append(CROSS_STRICT_DROP_REASONS[c])
    return "; ".join(out)


def _strict_member_facts(adduct, line) -> set:
    """The member fact texts of one backing pair (`line` = (its own heavy elements, `_own_line_read`)): '37Cl
    line of the neutral on ...' where the neutral holds most of the ion's atoms of the element, 'kx81Br line of
    the neutral on ... (the reagent supplies s of Br)' where the line substitutes more atoms than the reagent
    supplies."""
    o, rd = line
    els = o.split("|")
    if all(rd[e][0] == "majority" for e in els):
        return {f"{'+'.join(TOF_DIAG_LINES_OF[e] for e in els)} line of the neutral on {adduct}"}
    out = set()
    for e in els:
        kind, k, s = rd[e]
        iso = TOF_DIAG_LINES_OF[e]
        out.add(f"{iso} line of the neutral on {adduct}" if kind == "majority"
                else f"{k}x{iso} line of the neutral on {adduct} (the reagent supplies {s} of {e})")
    return out


def _strict_dropped(pairs, cls, own, reads, ion_only, adducts, gone, view) -> list[dict]:
    """One record per neutral in `gone` (held by the default TOF rule, left out by the strict one): neutral,
    `partner_adduct` (the adducts of the pairs the default rule holds it on, '|'-joined), and the reasons
    (`CROSS_STRICT_DROP_REASONS`: `reason` the texts '; '-joined, `reason_codes` the keys) read on every pair
    of the neutral that is not ion-only: a heavy 37Cl / 81Br line the strict rule could not count (on a row not
    Assigned or refuted in the merged ledger, the reagent's own, a line the reagent could have made alone --
    `reagent_supplies` {element: atoms the reagent supplies} --, an element the neutral lacks, a refuted 5b
    reading, the neutral's own line on a pair with no level -- 'no_level', no supply count -- or on an ion whose
    atoms cannot be read -- 'ion_unreadable'). A line of an element the neutral lacks reads 'reagent_line_only'
    when the ion carries that element (the adduct put it there: the reagent's 81Br on [M+Br]-, its 37Cl on
    [M+Cl]-) or the file flagged the line as the reagent's, else 'element_not_the_neutrals'. A curated per-file
    level with no curated-list identity on an Assigned, unrefuted merged row reads 'curated_per_file_only'
    ('merged_no_levels' instead when the merged ledger has no level to read, 'merged_no_context' when it has no
    context column to show one, 'curated_entry_not_counted' when such a row carries a list entry the route does not
    count -- view `listed_uncounted`). A neutral not held
    at the tier at all reads 'not_assigned' (or 'merged_refuted' when its only Assigned rows are 5b) alone.
    `cls` / `own` / `reads` / `ion_only` / `adducts` run along `pairs` (the default vote class, the neutral's own
    heavy line elements, `_own_line_read`, the ion-only flag, the adduct); `view` = `_merged_strict_view`."""
    out = []
    at_tier, refuted = view["at_tier"], view["refuted"]
    nfs = pairs["neutral_formula"].astype(str).tolist()
    ions = _col(pairs, "ion", "").tolist()
    for nf in sorted(gone):
        idx = [i for i, n in enumerate(nfs) if n == nf and not ion_only[i]]
        codes: set = set()
        supplies: dict = {}
        if nf not in at_tier:
            codes.add("merged_refuted" if any(n == nf for n, _ in refuted) else "not_assigned")
        else:
            for i in idx:
                lv = SCALE.legacy_trunk(pairs["evidence_level"].iloc[i])[0]
                lined = pairs["lined_elements"].iloc[i]
                lined = "" if lined is None or (not isinstance(lined, str) and pd.isna(lined)) else str(lined)
                heavy_lined = set(lined.split("|")) & TOF_VOTE_ELEMENTS
                if own[i]:
                    codes.add("merged_refuted" if (nf, adducts[i]) in refuted else "line_not_on_assigned_row")
                elif heavy_lined and lv == "5b":
                    codes.add("refuted")
                elif heavy_lined:
                    for e in sorted(heavy_lined):
                        r = reads[i].get(e)
                        if r is not None and r[0] in ("majority", "beyond"):
                            # the neutral's own line by the element rule, but the pair has no level
                            codes.add("no_level")
                        elif r is not None and r[0] == "unreadable":
                            codes.add("ion_unreadable")
                        elif r is not None:
                            codes.add("line_could_be_reagents")
                            supplies[e] = r[2]
                        elif truthy(_col(pairs, "reagent_only_iso", False).iloc[i]) or int(
                                (_strict_ion_atoms(nf, adducts[i], ions[i]) or {}).get(e, 0)) > 0:
                            # the neutral lacks E and the ion carries it: the adduct put it there
                            codes.add("reagent_line_only")
                        else:
                            codes.add("element_not_the_neutrals")
                if cls[i] >= 2:
                    # class 2 is a curated per-file level; a curated-list identity on an Assigned, unrefuted merged
                    # row would have kept the neutral -- unless the merged ledger cannot show one
                    codes.add("merged_no_levels" if view.get("no_levels")
                              else "merged_no_context" if view.get("no_context")
                              else "curated_entry_not_counted" if nf in view.get("listed_uncounted", {})
                              else "curated_per_file_only")
        codes_l = [c for c in CROSS_STRICT_DROP_REASONS if c in codes]
        rec = {"neutral": nf, "partner_adduct": "|".join(sorted({adducts[i] for i in idx if cls[i] >= 1})),
               "reason": cross_strict_reason_text(codes_l, supplies), "reason_codes": codes_l}
        if supplies:
            rec["reagent_supplies"] = dict(sorted(supplies.items()))
        out.append(rec)
    return out


def _source_run_dir(path) -> str | None:
    """The batch run dir a --corroborate path names (the dir itself or the one run an out-dir holds), else None."""
    path = os.path.expanduser(str(path).rstrip("/"))
    if not os.path.isdir(path):
        return None
    if os.path.isdir(os.path.join(path, "per_file")) or os.path.isfile(os.path.join(path, "merged_ledger.csv")):
        return path
    inner = [d for d in sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(d)
             and (os.path.isdir(os.path.join(d, "per_file")) or os.path.isfile(os.path.join(d, "merged_ledger.csv")))]
    return inner[0] if len(inner) == 1 else None


def _source_neutrals(per_file: dict, *, isomer_space=None, max_level: str = _VOTE_CROSS_MAX_LEVEL,
                     resolution=None, strict_merged: dict | None = None, members: list | None = None,
                     scope: str = CROSS_STRICT_SCOPE_DEFAULT, dropped: list | None = None) -> set[str]:
    """The neutral formulas a source ({label: ledger}) holds at `max_level` or
    better by its OWN evidence (the private decision, the ledgers pooled as ONE
    source with NO cross set, so a source run with --corroborate cannot hand a
    run back the agreement it got from it). Ion-only pairs never count. A
    ledger without a `role` column is a merged ledger: its stored private level
    (`evidence_level` + `evidence_axes`, written before peaky 0.10.0) is read
    instead; a merged ledger of the evidence scale carries no such class -- name
    the run dir. `resolution`: the source's own width model.

    `strict_merged` (the strict cross set; None = off): what the source run's
    MERGED ledger holds at `CROSS_STRICT_TIER` (`_merged_strict_view`). On a
    TOF-class source the strict rule ONLY NARROWS the default one: a neutral
    counts when the default TOF rule holds it (`_tof_vote_class_of` >= 1 on a
    pair that is not ion-only) AND it has a fact of its own on a merged row held
    there -- the strict set is always a subset of the default set. The facts:
    (a) an in-band 37Cl / 81Br line of an element the neutral
    itself carries and that is the neutral's (`_own_line_read`, `_own_line_elements`) -- under
    `scope` "row" (default) on a
    pair whose own merged row is held at the tier, under "neutral" on any pair of
    a neutral the merged ledger holds at the tier on some adduct; or (b) a
    curated-list identity: the merged row's `CROSS_STRICT_CURATED_COLUMN`
    carries a NAMED 'reflist:' / 'registry:' entry ('<id> = <name>') the levels'
    listed-token rule counts (`curated_lift_filter`: an active lift-role source,
    not a generic registry label; a class entry never counts -- a formula-only
    tag), that row is held at the tier
    at a level of its own other than 'reagent' and its pair is not refuted (no Assigned 5b row; a per-file
    private level never counts); the curated route is one of the criteria,
    never a way in for a neutral the default rule does not hold (a listed
    merged row over a per-file 5b or a class-0 reading, or with no per-file pair
    at all, stays out). A
    line of the adduct's element alone -- the reagent's 81Br on an [M+Br]- ion --
    confirms the ion's halogen and says nothing about the neutral, so it never
    puts the neutral in the set; a 13C / 34S / 18O line is no TOF fact. `members`
    (a list) receives one record per neutral that counts: neutral, the merged
    adducts that back it (under "neutral": every adduct at the tier), the tier,
    and the facts ('37Cl line of the neutral on ...', 'curated list registry:<family> = <name> (named) on ...',
    'curated list reflist:<id> = <name> (named) on ...').
    `dropped` (a list) receives one record per neutral the default rule holds
    and the strict rule leaves out (`_strict_dropped`: neutral, the adducts the
    default rule holds it on, the reasons of `CROSS_STRICT_DROP_REASONS`)."""
    frames = {k: f for k, f in per_file.items() if "role" in f.columns}
    merged = {k: f for k, f in per_file.items() if "role" not in f.columns}
    out: set[str] = set()
    if frames:
        pairs = _series_pooled({k: trim(f) for k, f in frames.items()}, cross=None, isomer_space=isomer_space,
                               resolution=resolution)
        if len(pairs):
            if instrument(resolution)[0] == "tof" and strict_merged is not None:
                # The strict rule only NARROWS the default one: a neutral counts when the default TOF rule holds
                # it (`_tof_vote_class_of` >= 1 on some pair) AND it has a fact of its own on a merged row the
                # partner holds Assigned (never one at the merged level 5b) -- an in-band 37Cl / 81Br line of an
                # element the neutral carries that is the neutral's (`_own_line_read`: the neutral holds more than
                # half of the ion's atoms of it, or the line substitutes more of its atoms than the reagent adduct
                # supplies) -- on that same row under scope "row"; on any pair of the neutral, with the neutral
                # Assigned on some adduct, under "neutral" -- or a curated-list identity (a 'reflist:' /
                # 'registry:' entry of the merged `context` column) on an Assigned merged row whose pair is not
                # refuted. The curated route is one of these criteria, never a way in for a neutral the default set
                # lacks; a per-file private level never counts as the curated identity.
                at_tier, rows = strict_merged["at_tier"], strict_merged["rows"]
                io_ = pairs["ion_only"].astype(bool).tolist()
                cls = [_tof_vote_class_of(a, b, c) for a, b, c in
                       zip(pairs["evidence_level"], pairs["evidence_axes"], pairs["lined_elements"])]
                default = {str(nf) for nf, c, io in zip(pairs["neutral_formula"], cls, io_) if c >= 1 and not io}
                default.discard("")
                ads = ["" if pd.isna(ad) else str(ad) for ad in pairs["adduct"]]
                nfs = pairs["neutral_formula"].astype(str).tolist()
                hv = _pair_heavy_lines({k: trim(f) for k, f in frames.items()}, resolution)
                reads = [_own_line_read(nf, ad, ion, ln, hv.get((nf, ad)))
                         for nf, ad, ion, ln in zip(nfs, ads, _col(pairs, "ion", ""), pairs["lined_elements"])]
                own = [_own_line_elements(lv, rd) for lv, rd in zip(pairs["evidence_level"], reads)]
                if scope == "neutral":
                    # a pair whose merged row is refuted (5b) gives no line under either scope
                    held = [bool(o) and nf in at_tier and (nf, ad) not in strict_merged["refuted"]
                            for o, nf, ad in zip(own, nfs, ads)]
                else:
                    held = [bool(o) and (nf, ad) in rows for o, nf, ad in zip(own, nfs, ads)]
                # {neutral: [(adduct, kind, what)]}: kind "line" (what = (the own heavy elements, `_own_line_read`))
                # or "curated" (what = the row's curated-list entries); the member text is written only when members
                # are asked for
                backing: dict = {}
                for o, rd, nf, ad, h, io in zip(own, reads, nfs, ads, held, io_):
                    if h and not io:
                        backing.setdefault(nf, []).append((ad, "line", (o, rd)))
                for nf, got in strict_merged["curated"].items():
                    for ad, code in got:
                        backing.setdefault(nf, []).append((ad, "curated", code))
                kept = set(backing) & default
                if members is not None:
                    for nf in sorted(kept):
                        mads = at_tier[nf] if scope == "neutral" else sorted({a for a, _, _ in backing[nf]})
                        facts = set()
                        for a, k, w in backing[nf]:
                            facts |= _strict_member_facts(a, w) if k == "line" else {f"curated list {w} on {a}"}
                        members.append({"neutral": nf, "partner_adduct": "|".join(mads),
                                        "partner_tier": CROSS_STRICT_TIER, "fact": "; ".join(sorted(facts))})
                if dropped is not None:
                    dropped.extend(_strict_dropped(pairs, cls, own, reads, io_, ads, default - kept, strict_merged))
                # every pair of a kept neutral (each has a non-ion-only pair the default holds; `ok` drops ion-only)
                held = pd.Series(pairs["neutral_formula"].astype(str).isin(kept).to_numpy(), index=pairs.index,
                                 dtype=bool)
            elif instrument(resolution)[0] == "tof":
                # a TOF source holds a neutral by what its own vote would count (`_tof_vote_class_of`)
                held = pd.Series([_tof_vote_class_of(a, b, c) >= 1 for a, b, c in
                                  zip(pairs["evidence_level"], pairs["evidence_axes"], pairs["lined_elements"])],
                                 index=pairs.index, dtype=bool)
            else:
                held = pd.Series([_cross_offered(a, b, max_level) for a, b in
                                  zip(pairs["evidence_level"], _col(pairs, "vote_cross_hold", ""))],
                                 index=pairs.index, dtype=bool)
            ok = held & ~pairs["ion_only"].astype(bool)
            out |= set(pairs.loc[ok, "neutral_formula"].astype(str))
    for label, f in merged.items():
        if "evidence_level" not in f.columns:
            raise ValueError(
                f"--corroborate source {label!r} carries neither the per-file predicate columns nor an "
                "evidence_level column (a merged ledger from before the levels?) -- name the run dir, "
                "whose per_file/ ledgers the source's own levels are computed from")
        if "evidence_axes" not in f.columns:
            raise ValueError(
                f"--corroborate source {label!r} is a merged ledger of the evidence scale (no evidence_axes): "
                "its levels are not the merge vote's class -- name the run dir, whose per_file/ ledgers "
                "the source's own class is computed from")
        f = f[~is_ion_only(f)]
        ok = np.array([_stored_own_good(lv, ax, max_level)
                       for lv, ax in zip(f["evidence_level"], _col(f, "evidence_axes", ""))], dtype=bool)
        out |= set(_col(f, "neutral_formula").loc[ok].dropna().astype(str))
    out.discard("")
    return out


#: why the strict cross set could not class a --corroborate source (it is then read by the default rule, or a
#: run whose per-file ledgers carry no role column by its stored levels: `read_by` on the record); '{klass}' is
#: filled per source
CROSS_STRICT_UNCLASSED = {
    "no_width_model": "no width model (a ledger CSV, a frame or an old run): instrument class unknown, "
                      "read by the default rule",
    "merged_only": "no per-file ledger with a role column (merged-ledger form only): no pooled lines to read, read "
                   "by its stored levels",
    "not_tof": "{klass}-class width model: the strict rule reads TOF-class sources only, read by the default rule",
    "merged_no_levels": "merged ledger has no evidence_level column, or it is blank on every Assigned row: "
                        "no 5b row to read, so no curated-list identity counts either, read by the strict rule on its "
                        "lines only",
    "merged_no_context": "merged ledger has no context column: no curated-list identity to read, read by the "
                         "strict rule on its lines and levels",
}


#: the rule a recorded source was read by, per `CROSS_STRICT_UNCLASSED` code (any other: "default rule")
CROSS_STRICT_READ_BY = {"merged_only": "stored levels", "merged_no_levels": "strict rule, lines only",
                        "merged_no_context": "strict rule, no curated lists"}
#: every `read_by` value a record can carry (the --cross-set-strict help names each)
CROSS_STRICT_READ_BY_VALUES = ("default rule", *dict.fromkeys(CROSS_STRICT_READ_BY.values()))
#: the `read_by` values of a source the strict rule itself judged (its neutrals are in `members` or `dropped`); a
#: source read by any other rule gives its neutrals by name in `not_judged`
CROSS_STRICT_JUDGED = ("strict rule", "strict rule, lines only", "strict rule, no curated lists")

#: why --cross-set-strict REFUSES a TOF-class --corroborate run dir (before any work): the strict rule cannot read
#: the partner's tier, and reading it by the default rule would undo the switch. '{columns}' / '{why}' are filled
CROSS_STRICT_REFUSALS = {
    "merged_missing": "has no merged_ledger.csv to read the neutral's tier from",
    "merged_empty": "has an empty merged_ledger.csv (no bytes, or a header and no rows): no tier to read",
    "merged_malformed": "has a merged_ledger.csv without the column(s) {columns}: no tier to read",
    "roles_damaged": "has a damaged list-roles record in batch_summary.json ({why}): the list roles its levels "
                     "read cannot be known",
}


def cross_strict_refusal(label, code, **fill) -> str:
    """The message --cross-set-strict refuses a TOF-class source with (`CROSS_STRICT_REFUSALS`), the source named."""
    return (f"--cross-set-strict: the TOF-class --corroborate source {label!r} "
            f"{CROSS_STRICT_REFUSALS[code].format(**fill)} -- name a run dir whose merged ledger and batch summary "
            "are whole, or run without the switch")


def _recorded_roles(run, label=None):
    """The universe roles a run dir recorded (batch_summary.json list_roles.universe_roles, as the run's levels read
    them), or None (nothing recorded: the roles in force are read). A damaged record -- a list or a string where a
    mapping is recorded, a sha256 that does not match, a roles text that does not read -- raises ValueError with
    the source named (`cross_strict_refusal` 'roles_damaged'), never a bare error."""
    from peaky.assignment import reflists as _RL
    try:
        with open(os.path.join(run, "batch_summary.json")) as fh:
            bs = json.load(fh)
    except (OSError, ValueError):
        return None
    name = label if label is not None else os.path.basename(str(run).rstrip("/"))
    if not isinstance(bs, dict):
        return None
    lr = bs.get("list_roles")
    if lr is None:
        return None
    if not isinstance(lr, dict):
        raise ValueError(cross_strict_refusal(name, "roles_damaged", why=f"list_roles is a {type(lr).__name__}"))
    rec = lr.get("universe_roles")
    if rec is not None and not isinstance(rec, dict):
        raise ValueError(cross_strict_refusal(name, "roles_damaged",
                                              why=f"list_roles.universe_roles is a {type(rec).__name__}"))
    try:
        return _RL.roles_from_record(rec)
    except Exception as exc:                  # any damage of the recorded text: refused with the source named
        raise ValueError(cross_strict_refusal(name, "roles_damaged", why=f"{type(exc).__name__}: {exc}")) from exc


def _merged_shape_problem(path) -> tuple[str | None, dict]:
    """(the `CROSS_STRICT_REFUSALS` code, its fill) when the merged ledger at `path` is missing, empty (no bytes,
    or a header and no rows) or lacks a column the strict rule reads (`CROSS_STRICT_MERGED_COLUMNS`); (None, {})
    when the strict rule can read it. Reads the header and one row only."""
    if path is None or not os.path.isfile(path):
        return "merged_missing", {}
    try:
        head = pd.read_csv(path, nrows=1)
    except pd.errors.EmptyDataError:
        return "merged_empty", {}
    missing = [c for c in CROSS_STRICT_MERGED_COLUMNS if c not in head.columns]
    if missing:
        return "merged_malformed", {"columns": ", ".join(missing)}
    if not len(head):
        return "merged_empty", {}
    return None, {}


def cross_strict_source_problem(src) -> str:
    """'' when --cross-set-strict can read `src`, else the refusal message (`cross_strict_refusal`): a TOF-class
    run dir whose merged ledger is missing, empty or lacks a column the strict rule reads, or whose recorded list
    roles are damaged. Any other source (a frame, a ledger CSV, a run of another or no class, a path that names no
    source -- refused later as before) gives ''. Cheap: the batch summary, the merged ledger's header and one row;
    the batch run and the CLI call it before any work."""
    if isinstance(src, pd.DataFrame):
        return ""
    if instrument(source_resolution(src))[0] != "tof":
        return ""
    try:
        label = resolve_source(src)[0]
    except (FileNotFoundError, OSError):
        return ""
    run = _source_run_dir(src)
    code, fill = _merged_shape_problem(os.path.join(run, "merged_ledger.csv") if run else None)
    if code is not None:
        return cross_strict_refusal(label, code, **fill)
    try:
        _recorded_roles(run, label)
    except ValueError as exc:
        return str(exc)
    return ""


def _read_merged_ledger(path) -> pd.DataFrame:
    """The merged ledger at `path` as the strict rule reads it: the evidence_level column as text (the level code
    'NA' is a code, not a missing value; a blank cell reads '')."""
    merged = pd.read_csv(path, low_memory=False)
    if "evidence_level" in merged.columns:
        lv = pd.read_csv(path, usecols=["evidence_level"], dtype=str, keep_default_na=False)["evidence_level"]
        merged["evidence_level"] = lv.to_numpy()
    return merged


def _read_strict_merged(path, roles=None) -> tuple[dict, str | None, dict]:
    """(the strict view of the merged ledger at `path` (`_merged_strict_view`), None, {}). A ledger the strict rule
    cannot read (missing, empty, a column of `CROSS_STRICT_MERGED_COLUMNS` missing) is refused (ValueError,
    `CROSS_STRICT_REFUSALS`; the callers check it first, `_merged_shape_problem`). A ledger with those columns but
    no evidence_level (or one blank on every Assigned row) gives the view (lines only, `no_levels`) AND the code
    'merged_no_levels'; one with levels but no `CROSS_STRICT_CURATED_COLUMN` the view AND 'merged_no_context': the
    source is read and recorded."""
    code, fill = _merged_shape_problem(path)
    if code is not None:
        raise ValueError(cross_strict_refusal(os.path.basename(os.path.dirname(str(path))), code, **fill))
    view = _merged_strict_view(_read_merged_ledger(path), roles=roles)
    if view["no_levels"]:
        return view, "merged_no_levels", {}
    if view["no_context"]:
        return view, "merged_no_context", {}
    return view, None, {}


def vote_cross_neutrals(sources, *, strict: bool = False, members: list | None = None,
                        unclassed: list | None = None, scope: str = CROSS_STRICT_SCOPE_DEFAULT,
                        dropped: list | None = None, not_judged: list | None = None,
                        roles_used: list | None = None) -> set[str]:
    """The merge vote's cross set from the --corroborate sources: for every
    source (a run dir, an out-dir holding one run, a ledger CSV, or a frame),
    the neutral formulas it holds by its own evidence at the private level 4b
    or better (`_source_neutrals`). A run dir is read through its per-file
    ledgers with its own width model. It feeds the vote's class only; it never
    moves an evidence level.

    `strict` (the --cross-set-strict switch, off by default) only narrows: a
    TOF-class run dir counts a neutral only when the default rule holds it AND
    it has a line of an element the neutral carries that is the neutral's (the
    neutral holds more than half of the ion's atoms of it, or the line
    substitutes more of its atoms than the reagent adduct supplies) or a
    curated-list identity of its merged row (`CROSS_STRICT_CURATED_COLUMN`), on a merged row held at
    `CROSS_STRICT_TIER` and not at the merged level 5b (`_source_neutrals`'
    `strict_merged`; `scope`, one of `CROSS_STRICT_SCOPES`, says whether the
    line must sit on that same row), so the strict set is a subset of the
    default set. A TOF-class run dir whose merged ledger is missing, empty
    or lacks a column the rule reads, or whose recorded list roles are
    damaged, is refused (ValueError, `cross_strict_source_problem`) before
    any of its ledgers is read.
    `members` (a list) receives one record per member such a source adds, with
    the source's name. `dropped` (a list) receives one record per (source,
    neutral) that such a source's default rule holds and its strict rule
    leaves out, with the reasons -- only for a neutral that is NOT in the
    returned set (a neutral another source keeps is never listed as dropped).
    `unclassed` (a list) receives one record ({source, reason, reason_code,
    read_by, n_neutrals}: `CROSS_STRICT_UNCLASSED`; `n_neutrals` = the
    neutrals the source put in the set by that rule) per source the strict
    rule could not class -- no width model, no per-file ledger with a role
    column, a width model of another class (Orbitrap) -- and per source whose
    merged ledger has no evidence_level column or a blank one, read on its
    lines alone ('merged_no_levels'), or no context column
    ('merged_no_context'). `not_judged` (a list) receives one record
    ({source, neutral, read_by, reason_code}) per neutral a source the strict
    rule did not judge put in the set (read by the default rule or by its
    stored levels: `CROSS_STRICT_JUDGED`), so every neutral of the set is
    named in `members` or there. `roles_used` (a list) receives one record
    ({source, list_roles, roles_sha256}) per source the strict rule judged:
    'recorded' when the partner run's batch summary recorded its list roles
    (those decide which list entries count), else 'in_force'."""
    if scope not in CROSS_STRICT_SCOPES:
        raise ValueError(f"cross_set_strict_scope must be one of {CROSS_STRICT_SCOPES}, got {scope!r}")
    out: set[str] = set()
    gone_all: list = []
    for src in sources or []:
        resolution = None
        strict_merged = None
        why: tuple | None = None          # (source label, CROSS_STRICT_UNCLASSED code, fill)
        if isinstance(src, pd.DataFrame):
            per_file = {"": src}
            label = "<frame>"
            if strict:
                why = (label, "no_width_model", {})
        else:
            label, files = resolve_source(src)
            resolution = source_resolution(src)
            klass = instrument(resolution)[0]
            run = roles = None
            if strict and klass == "tof":
                # refused before any ledger is read: a partner whose tier cannot be read would otherwise be read by
                # the default rule, which is what the switch removes
                problem = cross_strict_source_problem(src)
                if problem:
                    raise ValueError(problem)
                run = _source_run_dir(src)
                roles = _recorded_roles(run, label)
            per_file = {(os.path.basename(f) if len(files) > 1 else label): pd.read_csv(f, low_memory=False)
                        for f in files}
            if strict and klass == "tof":
                if not any("role" in f.columns for f in per_file.values()):
                    why = (label, "merged_only", {})
                else:
                    strict_merged, code, fill = _read_strict_merged(os.path.join(run, "merged_ledger.csv"),
                                                                    roles=roles)
                    if code is not None:
                        why = (label, code, fill)
                    if roles_used is not None:
                        from peaky.assignment import reflists as _RL
                        r = roles if roles is not None else _RL.roles_in_force()
                        roles_used.append({"source": label, "list_roles": "recorded" if roles is not None
                                           else "in_force", "roles_sha256": getattr(r, "sha256", None)})
            elif strict and klass is None:
                why = (label, "no_width_model", {})
            elif strict:
                why = (label, "not_tof", {"klass": "Orbitrap" if klass == "orbitrap" else str(klass)})
        got: list | None = [] if strict_merged is not None and members is not None else None
        gone: list | None = [] if strict_merged is not None and dropped is not None else None
        held = _source_neutrals(per_file, resolution=resolution, strict_merged=strict_merged, members=got,
                                scope=scope, dropped=gone)
        out |= held
        read_by = CROSS_STRICT_READ_BY.get(why[1], "default rule") if why is not None else "strict rule"
        if why is not None and unclassed is not None:
            unclassed.append({"source": why[0], "reason": CROSS_STRICT_UNCLASSED[why[1]].format(**why[2]),
                              "reason_code": why[1], "read_by": read_by, "n_neutrals": len(held)})
        if why is not None and not_judged is not None and read_by not in CROSS_STRICT_JUDGED:
            not_judged.extend({"source": why[0], "neutral": n, "read_by": read_by, "reason_code": why[1]}
                              for n in sorted(held))
        if got:
            members.extend({"source": label, **m} for m in got)
        if gone:
            gone_all.extend({"source": label, **d} for d in gone)
    if dropped is not None:
        # a neutral another source keeps (by the strict rule or by the rule of a source it could not class) is in
        # the set: it is not dropped
        dropped.extend(d for d in gone_all if d["neutral"] not in out)
    return out


def source_resolution(path) -> dict | None:
    """A run dir's width model as its batch_summary.json records it (the
    `resolution` dict), for a run dir or an out-dir holding one run; None for a
    ledger CSV or a run that recorded none (a class-less source)."""
    import json
    path = os.path.expanduser(str(path).rstrip("/"))
    if not os.path.isdir(path):
        return None
    run = path
    if not (os.path.isdir(os.path.join(path, "per_file")) or os.path.isfile(os.path.join(path, "merged_ledger.csv"))):
        inner = [d for d in sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(d)
                 and (os.path.isdir(os.path.join(d, "per_file")) or os.path.isfile(os.path.join(d, "merged_ledger.csv")))]
        if len(inner) != 1:
            return None
        run = inner[0]
    summary = os.path.join(run, "batch_summary.json")
    if not os.path.isfile(summary):
        return None
    try:
        res = json.load(open(summary)).get("resolution")
    except (OSError, ValueError):
        return None
    return res if isinstance(res, dict) and res.get("coef") is not None else None


# ---------------------------------------------------------------------------
# the evidence scale of peaky 0.10.0: entry points (machinery in peaky.assignment.levels)
# ---------------------------------------------------------------------------
def __getattr__(name):
    # `RunInputs` (levels.source) without importing the machinery at module load
    if name == "RunInputs":
        from peaky.assignment.levels.source import RunInputs
        return RunInputs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def source_from_frames(per_file: dict, *, run_inputs, mode: str = "run", name: str = "", label: str = "",
                       main=None, arm=None, wrong_adducts=(), control_ledger=None, hc0_table=None):
    """A Source of the evidence scale from in-memory FULL ledgers
    ({sample_id: ledger}) and `RunInputs` (levels/source.py). ``hc0_table``:
    the run's in-run HC0 table (levels.hc0.load_in_run)."""
    from peaky.assignment.levels import source as SRC
    return SRC.source_from_frames(per_file, run_inputs=run_inputs, mode=mode, name=name, label=label, main=main,
                                  arm=arm, wrong_adducts=wrong_adducts, control_ledger=control_ledger,
                                  hc0_table=hc0_table)


def source_from_run_dir(path, *, main=None, mode: str | None = None, name: str | None = None,
                        label: str | None = None):
    """A Source from a batch run directory, or from ONE ledger CSV (levelled
    alone, or in a ``main`` run's context like a decoy arm; ``mode``
    'adapted' or 'strict')."""
    from peaky.assignment.levels import source as SRC
    return SRC.source_from_run_dir(path, main=main, mode=mode, name=name, label=label)


def level_source(src, *, partners=None, same_air=None, axis_table=None, axis_fallback: bool = True) -> pd.DataFrame:
    """Level a Source: one row per (neutral_formula, adduct) with the scale's
    `COLUMNS` and the step facts. ``partners``: other-source partners
    (`partners_from`); ``same_air``: a TOF's other reagent channel
    (`levels.sameair.SameAir`; registration reads ``axis_table``, and with
    ``axis_fallback`` False never a table of the run directory)."""
    from peaky.assignment.levels import source as SRC
    return SRC.level_source(src, partners=partners, same_air=same_air, axis_table=axis_table,
                            axis_fallback=axis_fallback)


def level_batch(per_file: dict, *, run_inputs, partners=None, same_air=None, axis_table=None,
                hc0=None) -> pd.DataFrame:
    """A batch's per-file ledgers ({sample_id: ledger}, each as the batch reads it: targeted.merge_view) levelled
    as ONE pooled source (minima 3) with the run's other inputs (`RunInputs`). ``hc0``: the run's own in-run HC0
    table (levels.hc0.load_in_run; None: no table, nothing opens)."""
    return level_source(source_from_frames(per_file, run_inputs=run_inputs, mode="run", hc0_table=hc0),
                        partners=partners, same_air=same_air, axis_table=axis_table)


def partners_from(levels: pd.DataFrame, label: str, **kw) -> dict:
    """The other-source partners a levelled source gives (its route / ladder /
    listed pairs, not ion-only; side-channel route classes dropped while
    locked): {neutral: {route class: ['<label> <neutral> <adduct> <how>']}}."""
    from peaky.assignment.levels import routes as RT
    return RT.partners_from(levels, label, **kw)


def _resolution_dict(resolution) -> dict | None:
    """A width model as the dict a batch summary records (None without one)."""
    if resolution is None:
        return None
    if isinstance(resolution, dict):
        return resolution if resolution.get("coef") is not None else None
    from peaky.chem.resolution import Resolution
    return Resolution.coerce(resolution).as_dict()


def file_run_inputs(*, sample_id: str, reagent: str | None, context: str | None, resolution=None,
                    reflists_active=None, height_gate_cps=None, noise_edge_cps=None, degeneracy_cal="absent",
                    label: str = "", activation=None, reagent_halogen=DETECT_HALOGEN,
                    context_flags=None):
    """The `RunInputs` of ONE file levelled alone (the per-file stage, D2 b):
    no time series, no merged ledger, no batch checks; the file's gate and,
    when the degeneracy stage persisted one, its calibration (``degeneracy_cal``
    = (mu, sigma) | None = uncalibrated; the default 'absent' = not persisted:
    the window is then refitted from the file's own degeneracy counts).
    ``reagent_halogen``: the halogen of the run's declared channels
    (`channel_halogen`, C43) the pair facts read; the default counts the
    committed clusters. ``context_flags``: the run-level switches of the run's
    context profile (``contexts.profile_flags``), applied to the level's space."""
    from peaky.assignment.levels.source import RunInputs
    st = dict(sample_id=str(sample_id), height_gate_cps=height_gate_cps, noise_edge_cps=noise_edge_cps)
    if degeneracy_cal != "absent":
        st["degeneracy_cal"] = (None if degeneracy_cal is None
                                else {"mu": float(degeneracy_cal[0]), "sigma": float(degeneracy_cal[1])})
    summary = dict(reagent=reagent, context=context or "ambient-air", label=label or "",
                   reflists_active=[list(x) for x in (reflists_active or [])],
                   resolution=_resolution_dict(resolution), per_file=[st], reagent_halogen=reagent_halogen)
    if activation is not None:
        summary["reflists_context"] = activation
    if context_flags:
        summary["context_flags"] = dict(context_flags)
    return RunInputs(summary=summary, activation=activation)


#: the evidence text of a committed M0 row the per-file stage could not level
NO_REAGENT_TEXT = ("no level · the run's reagent profile is unknown (its adducts match no registered profile): "
                   "the enumeration space cannot be built")


#: ... and of one whose file has no calibrated window (an uncalibrated file levelled alone)
NO_WINDOW_TEXT = ("no level · the file is uncalibrated (no calibration core for the degeneracy audit) and, "
                  "levelled alone, has no run sigma to borrow: no calibrated window to enumerate competitors in")

#: ... and of every pair of a pooled source none of whose files is calibrated (no run window)
NO_RUN_WINDOW_TEXT = ("no level · no file of the source is calibrated (no calibration core for the degeneracy audit "
                      "in any file): no run window to enumerate competitors in")

#: the `would_lift` of a pair with no level because no file is calibrated: what the
#: calibration needs (tiers.CAL_MIN_N core rows, the degeneracy window's minimum, in
#: one file; or the batch-pooled core calpool.py lends when no file has them) -- on
#: every pair of a pooled source none of whose files is calibrated and whose pooled
#: core fell short, and on every committed row of an uncalibrated file levelled
#: alone (NO_WINDOW_LIFT)
NO_RUN_WINDOW_LIFT = (f"no file of this source calibrated (needs ≥ {_CAL_MIN_N} isotope-backed core rows in a file, "
                      f"or a batch-pooled core of ≥ {_CP.POOL_MIN_IONS} distinct carbon-bearing ions isotope-backed "
                      f"in ≥ {_CP.POOL_MIN_FILES} files)")
NO_WINDOW_LIFT = f"the file is not calibrated (needs ≥ {_CAL_MIN_N} isotope-backed core rows)"

#: why such a source, named by --corroborate, gives no other-source partners (the batch and
#: scripts/level_ledger.py log it and skip the source: its pairs carry no level, so none anchors a partner)
NO_RUN_WINDOW_PARTNERS = ("no file of the source is calibrated (no run window): its pairs carry no level, "
                          "so it gives no other-source partners")


def levels_not_assessed_reason(evidence, levels=None) -> str | None:
    """The run-level notice when the scale assessed nothing because no file was
    calibrated: no row carries a level of the scale (`LEVELS`) and some row's
    evidence is the no-window text (`NO_RUN_WINDOW_TEXT` on a pooled source,
    `NO_WINDOW_TEXT` on a file levelled alone). ``evidence`` / ``levels`` are a
    ledger's or a level frame's `evidence` and `evidence_level` columns. None
    when the scale did assess the run (or did not run: no such evidence)."""
    from peaky.assignment import tiers as _T
    ev = pd.Series(evidence if evidence is not None else [], dtype=object).dropna().astype(str)
    if not ev.isin([NO_RUN_WINDOW_TEXT, NO_WINDOW_TEXT]).any():
        return None
    if levels is not None:
        lv = pd.Series(levels, dtype=object).dropna().astype(str).str.strip()
        if lv.isin(LEVELS).any():
            return None
    return (f"Evidence levels were not assessed: no file had enough isotope-backed core rows (at least "
            f"{_T.CAL_MIN_N} High/Good organic M0 rows with an isotope line) to calibrate the degeneracy "
            "window, so every committed row reads no level and its claim tentative.")


def partner_source_problem(run_dir: str) -> str:
    """Why an Orbitrap-class --corroborate run dir cannot be levelled in this
    process, so gives no other-source partners ('' when it can): its batch
    summary names no reagent profile or context, or one this process does not
    know -- a run made under a ``--reagent-config`` profile, say. The partner
    tag is an optional extra: such a source is logged and skipped, never a
    crash of the batch that asked for it."""
    from peaky.chem import contexts as _X
    from peaky.chem import profiles as _PR
    try:
        with open(os.path.join(os.path.expanduser(str(run_dir)), "batch_summary.json")) as fh:
            summary = json.load(fh)
    except (OSError, ValueError) as exc:
        return f"its batch_summary.json cannot be read ({type(exc).__name__})"
    reagent, context = summary.get("reagent"), summary.get("context")
    if not reagent:
        return "its batch summary names no reagent profile"
    try:
        _PR.resolve(reagent)
    except (KeyError, ValueError):
        return f"its reagent profile {reagent!r} is not registered here"
    if not context:
        return "its batch summary names no context"
    try:
        _X.get_context(context)
    except (KeyError, ValueError):
        return f"its context {context!r} is not known here"
    return ""


def no_run_window(src) -> bool:
    """Whether an Orbitrap-class Source has no run window: none of its files is
    calibrated, so it is not levelled (`NO_RUN_WINDOW_TEXT`) and gives no
    other-source partners (`NO_RUN_WINDOW_PARTNERS`)."""
    from peaky.assignment.levels import source as SRC
    return SRC.no_run_window(src)


def _blank_columns(frame: pd.DataFrame) -> None:
    n = len(frame)
    for c in COLUMNS:
        frame[c] = pd.Series([pd.NA] * n, index=frame.index, dtype=object)


def _stamp_pairs(frame: pd.DataFrame, rows: pd.Series, pairs: pd.DataFrame | None) -> pd.Series:
    """Write `pairs`' COLUMNS onto the `rows` (a boolean mask) of `frame` by
    (neutral_formula, adduct), in place; returns the mask of the rows that
    found a pair."""
    hit_mask = pd.Series(False, index=frame.index)
    if pairs is None or pairs.empty or not rows.any():
        return hit_mask
    # a pair table written before the 5b reason fields (scale 0.11.0) lacks them: they stamp empty, never a KeyError
    right = pairs.reindex(columns=["neutral_formula", "adduct", *COLUMNS]).copy()
    right["__n"] = right["neutral_formula"].fillna("").astype(str)
    right["__a"] = right["adduct"].fillna("").astype(str)
    right = right.drop_duplicates(["__n", "__a"]).set_index(["__n", "__a"])
    sub = frame.loc[rows]
    idx = pd.MultiIndex.from_arrays([_col(sub, "neutral_formula").fillna("").astype(str).values,
                                     _col(sub, "adduct").fillna("").astype(str).values])
    hit = right.reindex(idx)
    found = hit["evidence_level"].notna().to_numpy()
    for c in COLUMNS:
        vals = hit[c].astype(object).to_numpy()
        vals = np.where(found, vals, pd.NA)
        frame.loc[sub.index, c] = pd.Series(vals, index=sub.index, dtype=object)
    hit_mask.loc[sub.index] = found
    return hit_mask


def _stamp_universe(frame: pd.DataFrame, rows: pd.Series, pairs: pd.DataFrame | None) -> None:
    """The name-universe columns (levels.naming.UNIVERSE_COLUMNS) of the pooled pairs onto the merged
    ledger rows, by (neutral_formula, adduct); only when the pairs carry them (a frame levelled before the universe
    adds nothing)."""
    from peaky.assignment.levels import naming as NM
    if pairs is None or pairs.empty or "universe_version" not in pairs.columns:
        return
    right = pairs.reindex(columns=["neutral_formula", "adduct", *NM.UNIVERSE_COLUMNS]).copy()
    right["__n"] = right["neutral_formula"].fillna("").astype(str)
    right["__a"] = right["adduct"].fillna("").astype(str)
    right = right.drop_duplicates(["__n", "__a"]).set_index(["__n", "__a"])
    idx = pd.MultiIndex.from_arrays([_col(frame, "neutral_formula").fillna("").astype(str).values,
                                     _col(frame, "adduct").fillna("").astype(str).values])
    hit = right.reindex(idx)
    ok = rows.to_numpy() & hit.index.isin(right.index)
    for c in NM.UNIVERSE_COLUMNS:
        vals = np.where(ok, hit[c].astype(object).to_numpy(), "")
        frame[c] = pd.Series(vals, index=frame.index, dtype=object)


def apply_levels(ledger: pd.DataFrame, *, cfg=None, resolution=None, run_inputs=None,
                 sample_id: str | None = None, pairs_out: list | None = None) -> dict:
    """The per-file `evidence` stage (D2 b): the file levelled ALONE in
    "adapted" mode (every file-count minimum 1, no time series, no merged
    ledger, no partners; the amine gate on its no-time-series path with the
    file's own ledger as the ion index and protected set; the window = the
    degeneracy stage's calibration). Writes `COLUMNS` on every committed M0
    row, in place (empty on every other row); returns {levels, claims,
    n_levelled, n_pairs, instrument}. The instrument class comes from
    ``resolution`` (else the run inputs' width model): a TOF-class or
    class-less file reads NA before any fact work. ``cfg`` is accepted for
    stage-call symmetry and not read. ``pairs_out``: a list the file's pair
    frame (`level_source`: the levels and the facts behind every pair, e.g.
    ``committed_reasons``) is appended to -- the per-file isotope guard
    (isoguard.guard_ledger) reads its facts from it instead of computing them
    again; nothing is appended when the file is not levelled."""
    sid = str(sample_id or "file")
    if run_inputs is None:
        run_inputs = file_run_inputs(sample_id=sid, reagent=None, context=None, resolution=resolution)
    summary = run_inputs.summary
    if resolution is not None:
        summary["resolution"] = _resolution_dict(resolution)
    pf = summary.get("per_file") or []
    if pf:
        sid = str(pf[0].get("sample_id") or sid)
    _blank_columns(ledger)
    role = _col(ledger, "role").astype(str)
    m0 = role == "M0"
    from peaky.assignment.levels import source as SRC
    src = SRC.source_from_frames({sid: ledger}, run_inputs=run_inputs, mode="adapted", name=sid, label=sid)
    klass, r200 = src.instrument()
    pairs, why = None, ""
    if klass != "orbitrap":
        # not assessed: the scale's columns only -- no fact work on a file it does not rate
        pairs = SRC.na_frame(src, facts=False)
    elif not summary.get("reagent"):
        why = NO_REAGENT_TEXT
    else:
        # the step-1 window: the degeneracy stage's calibration (else the D10
        # refit); a file with no calibration has no window of its own and, alone,
        # no run sigma to borrow -- it is not levelled, and says so
        from peaky.assignment.levels import context as CX
        src.win = CX.run_windows(summary, src.per_file)
        if not np.isfinite(CX.window_table(src.win)[1][1]):
            why = NO_WINDOW_TEXT
    if why:
        ledger.loc[m0, "evidence"] = why
        if why == NO_WINDOW_TEXT:
            ledger.loc[m0, "would_lift"] = NO_WINDOW_LIFT
    else:
        if pairs is None:
            pairs = level_source(src)
        _stamp_pairs(ledger, m0, pairs)
        if pairs_out is not None:
            pairs_out.append(pairs)
    ledger.loc[m0, "claim"] = [claim_class(v) for v in ledger.loc[m0, "evidence_level"]]
    lv = ledger.loc[m0, "evidence_level"]
    return {"levels": summarize(lv), "claims": summarize_claims(ledger.loc[m0, "claim"]),
            "n_levelled": int(lv.notna().sum()), "n_pairs": _n_pairs(ledger),
            "instrument": {"class": klass, "r200": None if not np.isfinite(r200) else round(float(r200), 1)}}


#: the evidence text of a merged row whose reading no pooled pair holds
NO_POOLED_PAIR_TEXT = "no pooled pair: a batch-level re-read"
#: ... and its `would_lift`
NO_POOLED_PAIR_LIFT = "batch-level re-read: the re-read pair is not levelled"

#: the levels of a re-read's pooled pair that the re-read row takes: an ION
#: established (2c / 3b / 3c / 4a / 4b / 4c: the re-read row is 4c -- the ion
#: formula only, its split open; the old 4b before the level gradient) or a
#: competitor ion left (5a, as the pair). A rejected pair (5b) is not carried --
#: its reasons belong to the replaced reading (the hydrocarbon a re-read retires
#: is 5b for being a hydrocarbon on an N-cluster) -- nor a bucket.
REREAD_ION_LEVELS = ("2c", "3b", "3c", "4a", "4b", "4c")      # 2c and 3b: scale 0.11.0; 4c: the level gradient
REREAD_CARRIED_LEVELS = REREAD_ION_LEVELS + ("5a",)


def _segment(evidence: str, key: str) -> str:
    """The text of the `<key>: ...` segment of an evidence string ('' if none)."""
    for seg in str(evidence or "").split(" · "):
        if seg.startswith(key + ": "):
            return seg[len(key) + 2:]
    return ""


def _reread_level(pair: pd.Series, source: tuple[str, str]) -> dict:
    """The COLUMNS of a batch-level re-read row from the pooled pair of the
    reading it replaced (`source`): the same ion, so the ion step's outcome is
    the pair's; the split is the re-read's own, and open."""
    lvl = str(pair["evidence_level"])
    ev = str(pair.get("evidence") or "")
    what = f"batch-level re-read of the pooled pair {source[0]} {source[1]}, the same ion"
    pair_split = _segment(ev, "split")
    split = f"{what} (that pair's split: {pair_split})" if pair_split else what
    out = {c: pair.get(c, pd.NA) for c in ("competitors_left", "tags", "context_source", "test_set")}
    out["context"] = pd.NA            # the pair's list matches name ITS neutral, not this one
    if lvl in REREAD_ION_LEVELS:
        out["evidence_level"] = "4c"
        out["evidence"] = " · ".join([
            SCALE.LEVEL_TEXT["4c"], f"ion: {_segment(ev, 'ion')}", f"split: open -- {split}", "positive fact: none",
            "named list: none", f"context source: {pair.get('context_source') or ''}",
            f"tags: {pair.get('tags') or 'none'}"])
        out["would_lift"] = f"split not pinned: {split}"
        out["ion_only_why"] = SCALE.ion_only_why_text(
            SCALE.ION_ONLY_REREAD, f"split open; the pooled pair {source[0]} {source[1]} holds the same ion"
            + (f" (that pair's split: {pair_split})" if pair_split else ""))
        out["fact_kind"] = ""
        out["fact_family"] = ""
    else:
        segs = [(f"split: {split}" if s.startswith("split: ") else s) for s in ev.split(" · ")]
        out["evidence_level"] = lvl
        out["evidence"] = " · ".join(segs)
        out["would_lift"] = pair.get("would_lift", pd.NA)
        # the carried level carries its reasons (a 5a ceiling in force on the pair is the ion's)
        for c in SCALE.REASON_COLUMNS:
            out[c] = pair.get(c, pd.NA)
        # the only carried level off REREAD_ION_LEVELS is 5a: off 4c (no ion_only_why) and below 4a (no fact)
        out["ion_only_why"] = ""
        out["fact_kind"] = ""
        out["fact_family"] = ""
    out["claim"] = claim_class(out["evidence_level"])
    return out


def stamp_merged(merged: pd.DataFrame, pairs: pd.DataFrame | None) -> pd.DataFrame:
    """Join the pooled levels (`level_batch`) onto a merged ledger by
    (neutral_formula, adduct) -- each merged row is one ion, so the join is
    one-to-one. Every merged row is a committed reading and carries a claim.

    A row whose reading no pooled pair holds is a batch-level re-read (the
    hydrocarbon-on-N-cluster re-read, the amine gate): its note names the
    reading it replaced (`cleanup.reread_source`), the same ion, whose pooled
    pair carries the ion's level. An ion that pair established (2c / 3b / 3c /
    4a / 4b / 4c) makes the re-read row 4c -- the ion established, its split
    open (claim 'ion'; `ion_only_why` 'batch-level re-read') -- and a
    competitor left (5a) leaves it 5a; the evidence names the
    pair (`_reread_level`). Any other such row -- no note, no pooled pair of the
    replaced reading, or a pair rejected (5b) or bucketed -- gets no level,
    claim tentative, the evidence `NO_POOLED_PAIR_TEXT` and the would_lift
    `NO_POOLED_PAIR_LIFT`."""
    out = merged.copy()
    _blank_columns(out)
    if not len(out):
        return out
    made = _REC.record_origin(out)              # a record-made row takes no pooled level (levels.records)
    hit = _stamp_pairs(out, ~made, pairs)
    _stamp_universe(out, ~made, pairs)
    out.loc[~hit, "evidence"] = NO_POOLED_PAIR_TEXT
    out.loc[~hit, "would_lift"] = NO_POOLED_PAIR_LIFT
    _REC.held_rows(out, made, pairs)
    if (~hit).any() and pairs is not None and len(pairs) and "tier_reason" in out.columns:
        from peaky.assignment.cleanup import reread_source
        by_pair = {(str(n), str(a)): i for i, (n, a) in
                   enumerate(zip(pairs["neutral_formula"], pairs["adduct"]))}
        for i in out.index[~hit & ~made]:
            src = reread_source(out.at[i, "tier_reason"])
            j = by_pair.get(src) if src else None
            if j is None or str(pairs["evidence_level"].iloc[j]) not in REREAD_CARRIED_LEVELS:
                continue
            for c, v in _reread_level(pairs.iloc[j], src).items():
                out.at[i, c] = v
    out["claim"] = pd.Series([claim_class(v) for v in out["evidence_level"]], index=out.index, dtype=object)
    return out
