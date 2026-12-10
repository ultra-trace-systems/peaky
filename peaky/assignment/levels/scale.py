"""The evidence scale's vocabulary: THE one definition source of every level code.

Everything that names a level code imports it from here: the codes and their order, which source may
emit which code, the meaning and "how to say it" texts, the claim each code supports, the test sets,
the legacy maps (the pre-0.10.0 trunk codes, the external MS2 review table), the colours, the merge vote's
private trunk classes and the internal pass's tokens. The why_code list (why a reading sits where it
sits) is its sibling, ``levels.vocab``.

The scale (0.11.0; the level gradient, 0.12.0): 1, 2a, 2b, 2c, 3a, 3b, 3c, 3d,
4a, 4b, 4c, 5a, 5b. At levels 4 and 5 the letter is a rank (4a above 4b above 4c); at levels 2 and 3 it is a kind
(where the evidence came from), never a rank. Levels 1, 2, 3b and 2c build on 4a, on every instrument; 3c, since
scale 0.13.0, on a pinned split (4b or 4a): exactly one compound for the neutral
formula in the name universe, named by a lifting source (levels.naming). The level gradient splits the old 4b: 4a = ion unique, split
pinned, >= 1 positive fact; 4b = the neutral formula BY EXCLUSION (ion unique, split pinned, no fact testable; every
name is a candidate unless the formula has exactly one named compound: 3c); 4c =
the ION formula only (the split open, or an ion-only channel; the reason in `ion_only_why`). 3a and 3d stay defined
and off (no rule assigns them; never emitted, never in an output vector).

The fact families (words only, no level moves): a positive fact is an ION fact (an own isotope
line: it confirms the ion formula and cannot tell the neutral / adduct split, since every split of one ion has the
same isotope pattern) or a SPLIT fact (the 15N label, a route, the same-air partner, the MS2 reagent release: it
shows which neutral on which adduct made the ion). NH4 tracking (an [M+NH4]+ trace that follows its own [M+H]+ / urea
parent) is a TAG only since scale 0.12.1 (a check of NH4 tracking against reference identifications): it pins no split and is no fact;
'tracking' stays a defined split kind so an older ledger's cells still read, and no row emits it. A 4a / 3c / 2c
row whose facts are all ion facts reads "ion confirmed by a measured line, split by exclusion"; one with a split fact
reads "split measured" (`FACT_FAMILY`, `fact_family`, `level_text`). No row says "neutral measured" without a split fact.

``evidence_level`` takes one of LEVELS (the codes the pipeline emits today: 2c 3b 3c 4a 4b 4c 5a 5b) or a
BUCKET (reagent, NA). The other codes of LEVEL_ORDER are defined and never assigned yet: a reader
must know them before any emitter writes one (an unknown letter reads as a level of an older scale and
blanks the whole run), so the vocabulary lands first. ``NA`` is written literally: pandas reads it as
NaN by default, so a reader that must tell "not assessed" from "no level" reads the ``claim`` column or
passes ``keep_default_na=False``.

The claim is what a reader may say about the committed formula: identified (1, 2a, 2b, 2c, 3a, 3c: a
named compound or structure), neutral (4a: a positive fact -- the split measured, or the ion confirmed by a measured
line with the split by exclusion; 4b: the neutral formula by exclusion
[placeholder ruling, the level gradient's reading]; 3b and 3d too, PLACEHOLDER: a class or a series is not a name), ion (4c:
the ion composition only) or tentative (5a, 5b, or a committed row with no level). Every code has its
claim set: none falls through to "tentative" by accident. The two buckets are reported beside the
claims, never folded into them: reagent ("reagent") and NA ("not assessed").
"""
from __future__ import annotations

import pandas as pd

__version__ = "0.12.0"  # SCALE_RELEASE 0.13.0: 3c by the name universe (LEVEL_MEANING 3c / 4b, LEVEL_TEXT_3C_ON_4B, level_text base, CLAIM_MEANING identified)
# 0.11.0: SCALE_RELEASE 0.12.1: NH4 tracking a tag only ('tracking' defined, never emitted: FACT_KINDS_RETIRED); 0.10.0: fact families (FACT_FAMILY: ion / split; fact_family; the family-aware 4a / 3c / 2c words, level_text); FACT_C13_OPEN reworded
# 0.9.1: FACT_C13_OPEN (the 13C fact that does not exclude +-2 C); 0.9.0: level gradient step 1: 4c emitted (the old 4b split by the pinned split), SCALE_RELEASE
# 0.12.0, the old-scale test keyed on the release's mark columns (`levelled_before_scale`), BOARD_LEVELS_0110
# 0.8.0: SCALE_RELEASE 0.11.0 (PREVIOUS_SCALE_RELEASE, BOARD_LEVELS_0100)
# 0.7.0: test_set in COLUMNS (orbitrap / tof-provisional on every level row)
# 0.6.0: 3b emitted (LEVELS, LEVEL_TEXT): an MS2 neutral loss on a 4a (levels.ms2)
# 0.5.0: 2c emitted (LEVELS), LIFT_LEVEL_1
# 0.4.0: REASON_COLUMNS (the 5b reason fields) + SCALE_MARK_COLUMNS
# 0.3.0: trunk 4c / 4d retired (a held 4b; vote classes and the --corroborate gate unchanged)
# 0.2.0: the one vocabulary (2a-2c, 3a, 3b, 3d defined, never assigned); no level moves

#: the scale's release, named in every level table and board row. 0.13.0 (the name
#: universe): 3c is a pinned split (4b or 4a) whose neutral formula has exactly one compound in the installed name
#: universe, named by a lifting source -- no positive fact needed (on a TOF, tof_3c_base = 4a keeps the fact); with no
#: universe installed nothing reaches 3c by name. The code set and the claims schema are 0.12.x's, so a 0.12.x ledger
#: is no old-scale ledger (its levels read as written; its 3c rows were made by the pre-universe rule), and a board
#: row's `scale` key keeps 0.12.x and 0.13.0 rows apart (no delta across them); 0.12.1 (an NH4 tracking check
#: against reference identifications): NH4 tracking is a tag only -- a committed [M+NH4]+ the amine gate keeps because it tracks its
#: parent leaves the split open (4c), and tracking is no 4a fact (urea runs: tracked 4a / 3c rows read 4c; the code
#: set and the columns are 0.12.0's, so a 0.12.0 ledger is no old-scale ledger: its levels read as written, and a
#: board row's `scale` key keeps 0.12.0 and 0.12.1 rows apart); 0.12.0 (the level gradient): 4c (the ion formula
#: only) split off 4b,
#: `ion_only_why` and `fact_kind`; 0.11.0: one scale (2c, 3b emitted; 3c and 2c build on 4a;
#: citable lists; the 13C, route and MS2 facts; test_set); 0.10.0: the evidence scale's first release
SCALE_RELEASE = "0.13.0"
#: the release of claims schema 3 (the scale before the level gradient), whose ledgers and board rows a reader still
#: renders as their own (no relevel). 0.12.0 and 0.12.1 share schema 4 and the code set with 0.13.0 (see SCALE_RELEASE)
PREVIOUS_SCALE_RELEASE = "0.11.0"
#: the evidence scale's first release (a claims-schema-2 board row)
FIRST_SCALE_RELEASE = "0.10.0"

# ---------------------------------------------------------------------------
# the codes
# ---------------------------------------------------------------------------
#: every code of the scale, best first (at levels 2 and 3 the order of the letters is no rank)
LEVEL_ORDER = ["1", "2a", "2b", "2c", "3a", "3b", "3c", "3d", "4a", "4b", "4c", "5a", "5b"]
#: the codes the pipeline emits today (MS1 levels); the rest of LEVEL_ORDER is defined, never assigned. 2c is
#: emitted since 0.11.0 (a 4a whose formula permits one structure by enumeration, levels.structures); 3b since 0.11.0 (a
#: 4a with an MS2 neutral loss above its own mass decoys, levels.ms2 -- only where a source carries MS2 facts)
#: 4c since the level gradient step 1 (the ion formula only -- the old 4b with its split open or an ion-only channel)
LEVELS = ["2c", "3b", "3c", "4a", "4b", "4c", "5a", "5b"]
BUCKETS = ["reagent", "NA"]
#: what the letter is at each level: a rank at levels 4-5, a kind (the evidence's source) at 2-3
LEVEL_ROLE = {"1": "none", "2a": "kind", "2b": "kind", "2c": "kind", "3a": "kind", "3b": "kind", "3c": "kind",
              "3d": "kind", "4a": "rank", "4b": "rank", "4c": "rank", "5a": "rank", "5b": "rank"}
#: which codes each source may emit under the scale's rules (not what is built: LEVELS is that).
#: MS1 reaches 2c (the formula permits one structure, by enumeration on a 4a) and 3c..5b; MS2 adds 2a
#: (library match), 2b (diagnostics leave one structure) and 3b (a neutral loss above its own mass decoys,
#: per loss); an authentic standard gives 1. No source emits 3a (no grade 3a for now) or 3d (off).
SOURCE_CODES = {
    "ms1": ("2c", "3c", "4a", "4b", "4c", "5a", "5b"),
    "ms2": ("2a", "2b", "3b"),
    "standard": ("1",),
}
#: the codes no source may emit today, with why
OFF_CODES = {"3a": "no grade 3a for now",
             "3d": "homologous series: off (a ladder is a tag)"}
#: codes whose texts (meaning, how to say it, claim) are placeholders until their words are settled
PLACEHOLDER_CODES = frozenset({"2a", "2b", "2c", "3a", "3b", "3d"})
PLACEHOLDER = " [placeholder wording]"

LEVEL_MEANING = {
    "1": "confirmed by an authentic standard in the same source and chemistry (never assigned)",
    "2a": "4a plus a library spectrum match (never assigned)" + PLACEHOLDER,
    "2b": "4a plus MS2 diagnostic evidence that leaves one structure (never assigned)" + PLACEHOLDER,
    "2c": "4a, and the formula permits a single structure, shown by enumeration" + PLACEHOLDER,
    "3a": "data and a list agree -- not a grade for now (never assigned)" + PLACEHOLDER,
    "3b": "a class from the data on a 4a: an MS2 neutral loss that beats its own mass decoys on its channel "
          "(the row names the loss)" + PLACEHOLDER,
    "3c": "ion established, neutral / adduct split pinned (4b or 4a); exactly one compound is known for the neutral "
          "formula across the integrated lists, and its name comes from a lifting source; on 4a, fact_family names "
          "the facts",
    # the 0.12.0 rule (3c needs a measured fact, 4a) is replaced in scale 0.13.0: 3c
    # may sit on 4b (rung_base); a TOF keeps the fact under tof_3c_base = 4a
    "3d": "a homologous series -- off (never assigned)" + PLACEHOLDER,
    "4a": "ion unique, split pinned, and >= 1 positive fact (the kinds in fact_kind, their family in fact_family): "
          "with a split fact (the 15N label, a route, the same-air partner, the MS2 reagent release) "
          "the split is measured; with ion facts only (own isotope lines of the neutral's elements: they confirm the "
          "ion formula and cannot tell the split) the ion is confirmed by a measured line and the split stands by "
          "exclusion, as at 4b",
    "4b": "neutral formula by exclusion: ion unique and split pinned, no positive fact testable; every name is a "
          "candidate unless the formula has exactly one compound, named by a lifting source (3c)",
    "4c": "ion formula only: the split is open, or the channel reads the ion only (the reason in ion_only_why)",
    "5a": "a competitor ion is left in the calibrated window",
    "5b": "rejected by a check, or nothing could be enumerated or tested",
    "reagent": "a reagent ion or reagent cluster (not levelled)",
    "NA": "not assessed on this instrument class",
}
#: how to say each code in outward text (what may be claimed)
LEVEL_SAY = {
    "1": "confirmed structure",
    "2a": "probable structure (library spectrum match)" + PLACEHOLDER,
    "2b": "probable structure (diagnostic evidence)" + PLACEHOLDER,
    "2c": "probable structure (the formula permits one structure)" + PLACEHOLDER,
    "3a": "candidate identity (data and list agree)" + PLACEHOLDER,
    "3b": "candidate class (from the data), isomers open" + PLACEHOLDER,
    "3c": "named candidate",
    "3d": "candidate series member, isomers open" + PLACEHOLDER,
    "4a": "neutral formula with a positive fact (the split measured, or the ion confirmed with the split by exclusion)",
    "4b": "neutral formula by exclusion",
    "4c": "ion formula only",
    "5a": "exact mass; competitors remain",
    "5b": "exact mass; untestable or contradicted",
    "reagent": "reagent ion",
    "NA": "not assessed",
}
#: the text a level opens a row's `evidence` string with (decide.records); the emitted codes only. 4a, 3c and 2c read
#: by the family of their facts (`level_text`); the entries here are the family-free fallback (a row whose facts
#: carry no family, e.g. a ledger written before the families)
LEVEL_TEXT = {"2c": "2c (4a + the formula permits one structure, by enumeration)",
              "3b": "3b (4a + an MS2 neutral loss above its own mass decoys)",
              "3c": "3c (split pinned + one compound for the formula in the universe, named by a lifting source)",
              "4a": "4a (split pinned + positive fact)", "4b": "4b (split pinned, no positive fact)",
              "4c": "4c (ion formula only)", "5a": "5a", "5b": "5b", "reagent": "reagent bucket"}

#: what would lift a level-2 row: level 1 is never assigned by the pipeline
LIFT_LEVEL_1 = ("level 1 needs an authentic standard on the same instrument and reagent ion, plus an orthogonal method "
                "(not automatic)")

# ---------------------------------------------------------------------------
# the claims
# ---------------------------------------------------------------------------
CLAIMS = ("identified", "neutral", "ion", "tentative")
CLAIM_REAGENT = "reagent"
CLAIM_NA = "not assessed"
CLAIM_KEYS = CLAIMS + (CLAIM_REAGENT, CLAIM_NA)
#: the compound or structure is named (3a never assigned; 2a-2c placeholder rulings)
CLAIM_IDENTIFIED = frozenset({"1", "2a", "2b", "2c", "3a", "3c"})
#: the neutral formula: with a positive fact (4a: the split measured, or the ion confirmed with the split by exclusion)
#: or by exclusion (4b, the level gradient's reading: PLACEHOLDER ruling); 3b (a class) and 3d (a series) name no compound: PLACEHOLDER
#: ruling. The claim does not read the fact family: an isotope-only 4a stays 'neutral'
CLAIM_NEUTRAL = frozenset({"4a", "4b", "3b", "3d"})
#: the ion formula only (4c, the level gradient)
CLAIM_ION = frozenset({"4c"})
CLAIM_TENTATIVE = frozenset({"5a", "5b"})
#: the claim of every code: each code is in exactly one set
CLAIM_OF = {**{c: "identified" for c in CLAIM_IDENTIFIED}, **{c: "neutral" for c in CLAIM_NEUTRAL},
            **{c: "ion" for c in CLAIM_ION}, **{c: "tentative" for c in CLAIM_TENTATIVE},
            "reagent": CLAIM_REAGENT, "NA": CLAIM_NA}
CLAIM_MEANING = {
    "identified": ("the compound or its structure is identified: on a pinned split (4b or 4a) the neutral formula has "
                   "exactly one compound in the name universe, named by a lifting source (3c), or on an established "
                   "neutral (4a) the formula permits a single structure, named or not (2c); the standard and spectrum "
                   "levels count too once assigned. 3b (a class) and 3d (a series) name no compound and read "
                   "'neutral'"),
    "neutral": ("the neutral formula among the run's declared reagent channels, no named identity: with a positive "
                "fact (4a: ion and split pinned; a split fact measures the split, an ion fact -- an own isotope line "
                "-- confirms the ion and leaves the split by exclusion) or by exclusion (4b: ion and split pinned, no "
                "fact testable). A side channel the run keeps locked (e.g. "
                "formate or acetate on a nitrate source) could re-read an [M-H]- ion as a cluster of a smaller "
                "neutral; where one would, the row's evidence says 'side channels locked'"),
    "ion": "the ion composition is established (4c); the neutral / adduct split or the process stays open",
    "tentative": "a competitor is left, the reading is rejected, or the row has no level (5a, 5b, none)",
    "reagent": "a reagent ion or reagent cluster (not levelled)",
    "not assessed": "not assessed on this instrument class (the scale needs an Orbitrap-class width model)",
}

# ---------------------------------------------------------------------------
# the test sets: which reference check a row's level was validated on
# ---------------------------------------------------------------------------
TEST_SET_ORBITRAP = "orbitrap"
TEST_SET_TOF = "tof-provisional"   # lifted when the TOF test set passes the same truth check as the Orbitrap's
TEST_SETS = (TEST_SET_ORBITRAP, TEST_SET_TOF)
#: instrument class (evidence.instrument) -> test set; any other class is not assessed (no test set)
TEST_SET_OF_CLASS = {"orbitrap": TEST_SET_ORBITRAP, "tof": TEST_SET_TOF}


def test_set_of(instrument_class) -> str:
    """The test set of a row levelled on `instrument_class` ('' when the class is not assessed)."""
    return TEST_SET_OF_CLASS.get(str(instrument_class or "").strip().lower(), "")


test_set_of.__test__ = False   # not a pytest test

# ---------------------------------------------------------------------------
# legacy codes
# ---------------------------------------------------------------------------
#: the trunk codes that map onto a code of this scale by rule alone: 4c / 4d (a unique formula with no axis; the ion
#: pinned, the neutral not) read the ion formula only, this scale's 4c (the level gradient; they mapped to the old 4b, whose 'ion'
#: claim 4c now carries). A LEGACY map: it runs only on a ledger levelled before the scale (`levelled_before_scale`),
#: never on this scale's own 4c. Every other trunk code needs a re-level (a trunk 4a, 3a or 2b is not this scale's)
LEGACY_TRUNK = {"4c": "4c", "4d": "4c"}
#: the external MS2 review table's codes that map by rule alone: its 4c ("formula confirmed": no split stated) maps
#: to this scale's 4c, the ion claim it mapped to before the level gradient (as the old 4b); 4a only by passing the 4a test
LEGACY_MS2_TABLE = {"4c": "4c"}
LEGACY_MAPS = {"trunk": LEGACY_TRUNK, "ms2_table": LEGACY_MS2_TABLE}


def legacy_level(code, table: str = "trunk"):
    """The code of this scale a legacy `code` maps to by rule (`LEGACY_MAPS[table]`), else None (re-level)."""
    if code is None or (not isinstance(code, str) and pd.isna(code)):
        return None
    return LEGACY_MAPS[table].get(str(code).strip())


# the merge vote's private trunk classes (the pre-0.10.0 decision; never shown). The classes are kept exactly as
# they were; the trunk codes 4c and 4d retired in scale 0.11.0.
#: the private decision's codes, best first (no 4c / 4d since scale 0.11.0)
TRUNK_ORDER = ["1", "2a", "2b", "3a", "3b", "4a", "4b", "5a", "5b"]
#: the retired trunk codes: a pre-0.10 merged ledger may still store them. A legacy reader reads each as the
#: held 4b it became (`TRUNK_LEGACY_HOLD`): vote class 1, never offered to the --corroborate gate at 4b
TRUNK_LEGACY_CODES = ("4c", "4d")
#: why a private 4b is held out of the --corroborate gate (the column `vote_cross_hold`; '' = not held):
#: 'exact_mass_only' -- a unique formula on a resolved peak and no axis (was 4c); 'ion_pinned_only' -- the ion is
#: pinned and the neutral is not: an ion-only channel with its own 13C line, or the reagent's satellite alone (was 4d)
VOTE_CROSS_HOLD_EXACT_MASS = "exact_mass_only"
VOTE_CROSS_HOLD_ION_PINNED = "ion_pinned_only"
VOTE_CROSS_HOLDS = (VOTE_CROSS_HOLD_EXACT_MASS, VOTE_CROSS_HOLD_ION_PINNED)
TRUNK_LEGACY_HOLD = {"4c": VOTE_CROSS_HOLD_EXACT_MASS, "4d": VOTE_CROSS_HOLD_ION_PINNED}
#: the scorecard's pre-0.10.0 board vector (a schema-1 board row carries these counts; rendered as it was)
LEGACY_BOARD_LEVELS = ("2b", "3a", "3b", "4a", "4b", "4c", "4d", "5a", "5b")
#: the scorecard's 0.10.0 board vector (a schema-2 board row carries these counts; rendered as it was)
BOARD_LEVELS_0100 = ("3c", "4a", "4b", "5a", "5b", "reagent", "NA")
#: the scorecard's 0.11.0 board vector (a schema-3 board row carries these counts; rendered as it was: its 4b is the
#: old 4b, the pinned and the open split together)
BOARD_LEVELS_0110 = ("2c", "3b", "3c", "4a", "4b", "5a", "5b", "reagent", "NA")
#: class 2: the neutral established (a curated identity or class, the acid branch, or two axes with one outside
#: the channel) -- plus any reading the --corroborate source backs
TRUNK_VOTE_GOOD = frozenset({"1", "2a", "2b", "3a", "3b", "4a"})
#: class 1: the formula or the ion confirmed, the neutral not (a held 4b included; a legacy 4c / 4d reads as one)
TRUNK_VOTE_MID = frozenset({"4b"})
#: a TOF-class source's class 2: a curated identity only
TRUNK_VOTE_TOF_GOOD = frozenset({"1", "2a", "2b", "3a"})
#: the --corroborate source gate: a source neutral corroborates up to this trunk code (an unheld 4b)
TRUNK_VOTE_CROSS_MAX_LEVEL = "4b"
#: a source corroborates the neutrals it holds at one of these trunk codes by its own evidence (4b or better;
#: 1 and 2a never fire; a held 4b does not) -- scripts/level_ledger.py's fixed reference
TRUNK_CORROBORATING = frozenset({"1", "2a", "2b", "3a", "3b", "4a", "4b"})


def legacy_trunk(code) -> tuple[str, str]:
    """(trunk code, vote-cross hold) of a stored private code: a retired 4c / 4d reads as the held 4b it became;
    any other code as itself with no hold. A missing code reads ('', '')."""
    if code is None or (not isinstance(code, str) and pd.isna(code)):
        return "", ""
    c = str(code).strip()
    return ("4b", TRUNK_LEGACY_HOLD[c]) if c in TRUNK_LEGACY_HOLD else (c, "")


# ---------------------------------------------------------------------------
# the internal pass's tokens (never written, never levels; decide.inpass, routes.anchor_kind)
# ---------------------------------------------------------------------------
#: two ion routes of one neutral; + a context list naming it
INPASS_ROUTES = "routes"
INPASS_ROUTES_LISTED = "routes+listed"
#: an anchored homologue ladder; + a context list naming it
INPASS_LADDER = "ladder"
INPASS_LADDER_LISTED = "ladder+listed"
#: the in-pass list anchor shares the name of the level it becomes (3c)
INPASS_LISTED = "3c"
#: the in-pass tokens that anchor a pair (an other-source partner, the series exclusion)
INPASS_ANCHORS = frozenset({INPASS_ROUTES, INPASS_ROUTES_LISTED, INPASS_LADDER, INPASS_LADDER_LISTED, INPASS_LISTED})
#: the route anchors (the ladder pass reads them)
INPASS_ROUTE_ANCHORS = frozenset({INPASS_ROUTES, INPASS_ROUTES_LISTED})
INPASS_LISTED_ANCHORS = frozenset({INPASS_ROUTES_LISTED, INPASS_LADDER_LISTED})

# ---------------------------------------------------------------------------
# colours (the claim colours; 5b its own red)
# ---------------------------------------------------------------------------
CLAIM_COLOUR = {"identified": "#1D9E75", "neutral": "#5FB89A", "ion": "#378ADD", "tentative": "#E0A93B",
                "reagent": "#8E7CC3", "not assessed": "#7F8C99", "unmatched": "#C8C8C8"}
#: any other letter (a run levelled before the scale) is grey, never a KeyError (`.get(k, LEVEL_COLOUR_OTHER)`)
LEVEL_COLOUR = {**{c: CLAIM_COLOUR[CLAIM_OF[c]] for c in LEVEL_ORDER}, "5b": "#C0504D",
                "reagent": "#8E7CC3", "NA": "#7F8C99"}
LEVEL_COLOUR_OTHER = "#B0B0B0"

# ---------------------------------------------------------------------------
# the columns
# ---------------------------------------------------------------------------
#: the 5b reason fields (one 5b, the row records why): '|'-joined why_code tokens of the
#: closed list (levels.vocab) and their notes (' || '-joined, one per token). `rejected_by` (groups 1-2: what argued
#: against the reading) and `untested` (groups 3, 4, 6: what could not be run) are empty off 5b; `ceilings` (group
#: 5: the 5a ceilings in force, never a rejection) is written on a 5a row only
REASON_COLUMNS = ("rejected_by", "rejected_note", "untested", "untested_why", "ceilings")
#: the columns a ledger levelled on the scale has carried since 0.10.0 (a reader that asks "is this ledger on the
#: scale?" keys on these: a ledger written before the reason fields is still one)
SCALE_MARK_COLUMNS = ("evidence_level", "evidence", "would_lift", "competitors_left", "tags", "context",
                      "context_source", "claim")
#: the level gradient's columns (SCALE_RELEASE 0.12.0): `ion_only_why` -- why a row reads the ion formula
#: only (4c: the ION_ONLY_WHY kind, then the detail; '' off 4c); `fact_kind` -- the kinds of the positive facts behind a
#: 4a / 3c / 2c / 3b row, each family before its kinds ('ion: 13C | split: 15N label', `fact_kind_text`; '' below
#: 4a); `fact_family` -- their families ('ion', 'split' or 'ion|split'; '' below 4a)
GRADIENT_COLUMNS = ("ion_only_why", "fact_kind", "fact_family")
#: the columns every committed M0 row carries (empty off M0)
#: `test_set`: the reference check the row's level was validated on (`test_set_of` its instrument class:
#: 'orbitrap', 'tof-provisional'; '' where the class is not assessed or the row has no level)
COLUMNS = ("evidence_level", "evidence", "would_lift", "competitors_left", "tags", "context", "context_source",
           "test_set", *REASON_COLUMNS, *GRADIENT_COLUMNS, "claim")
#: in-memory columns of a level frame that no written table carries: the internal pass's raw level / why (its
#: route and ladder tokens are not levels of the scale); the tables carry `anchor_kind` / `anchor_why` instead
INTERNAL_COLUMNS = ("inpass_level", "inpass_why")
#: column names a ledger levelled before the scale carries: no new field may take one (a reader would read
#: the whole run as old-scale and blank its levels)
RESERVED_OLD_COLUMNS = ("evidence_axes", "level_reason", "n_plausible_structures")
#: a code this scale took over from a RETIRED trunk letter, with the column only a ledger of the release that emits it
#: carries: 4c was a pre-0.10.0 trunk code (exact mass only); since 0.12.0 it is this scale's ion-only grade, and a
#: 0.12.0 ledger always carries `ion_only_why`. A 4c without that column is the old trunk letter (an old-scale ledger,
#: even one whose `evidence_axes` / `level_reason` were dropped); 0.10.0 / 0.11.0 ledgers never wrote a 4c
REUSED_CODE_MARK = {"4c": "ion_only_why"}

# ---------------------------------------------------------------------------
# the gradient's kinds
# ---------------------------------------------------------------------------
#: why a row reads 4c (`ion_only_why`, the kind before ': '): an ion-only channel ([M]-. electron attachment ...), an
#: acid cluster (Y + HNO3 or Y's cluster: the same ion), a row a record made (levels.records), a batch-level re-read
#: of a pooled pair (evidence.stamp_merged), or the split open (the detail names how)
ION_ONLY_CHANNEL = "ion-only channel"
ION_ONLY_ACID_CLUSTER = "acid cluster"
ION_ONLY_RECORD = "record-made row"
ION_ONLY_REREAD = "batch-level re-read"
ION_ONLY_SPLIT_OPEN = "split open"
ION_ONLY_WHY = (ION_ONLY_CHANNEL, ION_ONLY_ACID_CLUSTER, ION_ONLY_RECORD, ION_ONLY_REREAD, ION_ONLY_SPLIT_OPEN)
#: the kinds of positive fact (`fact_kind`): an own isotope line per element of the neutral, the 15N label, a route
#: (two ion routes co-varying), the same-air partner's fact, the MS2 reagent release. 'other adduct' (a fact on
#: another adduct of the same neutral, carried by a calibrated co-variation link) is defined and not built yet.
#: 'tracking' (NH4 tracking) is defined and never emitted since 0.12.1 (a tag only: FACT_KINDS_RETIRED); it stays so an
#: older ledger's `fact_kind` cell still reads
FACT_LINE_OF_ELEMENT = {"C": "13C", "S": "34S", "Cl": "37Cl", "Br": "81Br", "Si": "Si", "O": "18O", "N": "15N line",
                        "H": "2H"}
#: an own line of an element with no entry above (none is testable today)
FACT_OTHER_LINE = "other line"
#: a 13C fact whose reading does not resolve the carbon count: the carbon range its reading
#: admits (`c13_c_range`: the counts n' whose predicted line sits in the band, or rule C's tolerance) is more than the
#: formula's own count. Still a 4a fact (an ion fact); the label says only that a 13C line of about the right size is
#: there. '13C' itself is then a 13C fact whose range is exactly {nC} (or one from a path that reads no range: the
#: per-file 13C gate)
FACT_C13_OPEN = "13C line in band (count not resolved)"
#: the label FACT_C13_OPEN replaced (scale 0.9.1): a reader of an older ledger maps it with `fact_kinds_of`
FACT_C13_OPEN_OLD = "13C (+-2 C not excluded)"
FACT_KINDS = ("13C", FACT_C13_OPEN, "34S", "37Cl", "81Br", "Si", "18O", "15N line", "2H", FACT_OTHER_LINE, "15N label", "tracking",
              "route", "same-air", "other adduct", "MS2 release")
#: kinds no row emits any more (still read from an older ledger): NH4 tracking, a tag only since scale 0.12.1
FACT_KINDS_RETIRED = frozenset({"tracking"})

#: the fact families (docs/EVIDENCE_LEVELS.md section 2.1.1): an ION fact belongs to the ion
#: -- an own isotope line confirms the ion formula (that element, in about that amount; a real monoisotopic ion) and
#: can never tell the neutral / adduct split, since every split of one ion has the same isotope pattern; a SPLIT fact
#: shows which neutral on which adduct made the ion (the 15N label: the reagent's own atom is in the ion; a route: the
#: same neutral on a second adduct, co-varying; the same-air partner; the MS2 reagent release; 'other adduct', defined
#: and not built; 'tracking', retired: FACT_KINDS_RETIRED). The family changes words only, never a level or a claim
FAMILY_ION = "ion"
FAMILY_SPLIT = "split"
FACT_FAMILIES = (FAMILY_ION, FAMILY_SPLIT)
FACT_FAMILY = {**{k: FAMILY_ION for k in ("13C", FACT_C13_OPEN, "34S", "37Cl", "81Br", "Si", "18O", "15N line", "2H",
                                          FACT_OTHER_LINE)},
               **{k: FAMILY_SPLIT for k in ("15N label", "tracking", "route", "same-air", "other adduct",
                                            "MS2 release")}}
assert set(FACT_FAMILY) == set(FACT_KINDS)
#: what a 4a / 3c / 2c row says about its neutral, by the families of its facts: a split fact measures the split; ion
#: facts alone confirm the ion and leave the split by exclusion
FAMILY_SAY = {FAMILY_ION: "ion confirmed by a measured line, split by exclusion", FAMILY_SPLIT: "split measured"}
#: the positive-fact text (`positive_fact`) prints each fact's family before it, "<family>: <fact>"
FAMILY_PREFIXES = tuple(f"{f}: " for f in FACT_FAMILIES)
#: the levels whose opening text reads by the family (`level_text`)
FAMILY_LEVELS = ("4a", "3c", "2c")


def _known_kinds(kinds) -> set:
    ks = set(kinds or ())
    unknown = ks - set(FACT_KINDS)
    if unknown:
        raise ValueError(f"fact kind(s) {sorted(unknown)} not in scale.FACT_KINDS")
    return ks


def fact_kind_text(kinds) -> str:
    """The `fact_kind` cell of a set of FACT_KINDS: each family, then its kinds in FACT_KINDS order -- 'ion: 13C, 34S
    | split: 15N label' ('' for none). `fact_kinds_of` reads it back (and the plain '|'-joined cell of scale 0.9)."""
    ks = _known_kinds(kinds)
    parts = []
    for fam in FACT_FAMILIES:
        got = [k for k in FACT_KINDS if k in ks and FACT_FAMILY[k] == fam]
        if got:
            parts.append(f"{fam}: " + ", ".join(got))
    return " | ".join(parts)


def fact_kinds_of(cell) -> set:
    """The FACT_KINDS of a `fact_kind` cell: this scale's 'ion: 13C, 34S | split: 15N label', or the family-free
    '13C|34S|15N label' of scale 0.9 (its '13C (+-2 C not excluded)' read as FACT_C13_OPEN). A missing cell reads
    empty; an unknown kind raises."""
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return set()
    out = set()
    for part in str(cell).split("|"):
        part = part.strip()
        for pre in FAMILY_PREFIXES:
            if part.startswith(pre):
                part = part[len(pre):]
        for k in part.split(", "):
            k = k.strip()
            if k:
                out.add(FACT_C13_OPEN if k == FACT_C13_OPEN_OLD else k)
    return _known_kinds(out)


def fact_family_text(kinds) -> str:
    """The `fact_family` cell of a set of FACT_KINDS: 'ion', 'split' or 'ion|split' ('' for none)."""
    ks = _known_kinds(kinds)
    return "|".join(f for f in FACT_FAMILIES if any(FACT_FAMILY[k] == f for k in ks))


def family_say(family) -> str:
    """What a row with facts of `family` (a `fact_family` cell) says about its neutral: 'split measured' with a split
    fact, 'ion confirmed by a measured line, split by exclusion' with ion facts only, '' with none."""
    fams = set(str(family or "").split("|"))
    if FAMILY_SPLIT in fams:
        return FAMILY_SAY[FAMILY_SPLIT]
    if FAMILY_ION in fams:
        return FAMILY_SAY[FAMILY_ION]
    return ""


#: a 3c whose split is pinned by exclusion with no positive fact (scale 0.13.0: rung_base 4b)
LEVEL_TEXT_3C_ON_4B = ("3c (split pinned by exclusion, no positive fact + one compound for the formula in the universe, "
                       "named by a lifting source)")
#: the opening text of a 3c made by the pre-universe rule (a named context-list entry on 4a); kept so older ledgers
#: and levels.ms2 on them read
LEVEL_TEXT_3C_LEGACY = "3c (split pinned + positive fact + named context-list entry)"
#: the 3c clause after the facts' family
LEVEL_3C_NAME_CLAUSE = "one compound for the formula in the universe, named by a lifting source"


def level_text(level, family="", base="") -> str:
    """The text a row's `evidence` opens with: a 4a / 3c / 2c by the family of its facts (`family_say`) -- '4a (split
    measured)', '3c (ion confirmed by a measured line, split by exclusion + one compound ...)', ...; a 3c on 4b
    (``base`` '4b') reads LEVEL_TEXT_3C_ON_4B; any other code, or a 4a / 3c / 2c with no family, reads LEVEL_TEXT."""
    if level == "3c" and base == "4b":
        return LEVEL_TEXT_3C_ON_4B
    say = family_say(family) if level in FAMILY_LEVELS else ""
    if not say:
        return LEVEL_TEXT[level]
    if level == "4a":
        return f"4a ({say})"
    if level == "3c":
        return f"3c ({say} + {LEVEL_3C_NAME_CLAUSE})"
    return f"2c (4a: {say} + the formula permits one structure, by enumeration)"


def positive_fact_family(segment) -> str:
    """The family of one `positive_fact` segment ('' when it carries no family prefix)."""
    seg = str(segment or "").strip()
    return next((f for f, pre in zip(FACT_FAMILIES, FAMILY_PREFIXES) if seg.startswith(pre)), "")


def strip_family(segment) -> str:
    """One `positive_fact` segment without its family prefix."""
    seg = str(segment or "").strip()
    for pre in FAMILY_PREFIXES:
        if seg.startswith(pre):
            return seg[len(pre):]
    return seg


def ion_only_why_text(kind: str, detail: str = "") -> str:
    """The `ion_only_why` cell: the ION_ONLY_WHY kind, then ': ' and the detail when there is one."""
    if kind not in ION_ONLY_WHY:
        raise ValueError(f"ion_only_why kind {kind!r} not in scale.ION_ONLY_WHY")
    return f"{kind}: {detail}" if detail else kind


def levelled_before_scale(frame: pd.DataFrame) -> bool:
    """Whether a ledger (its `evidence_level` and its columns) was levelled on a scale before this one: it carries a
    RESERVED_OLD_COLUMNS column, a letter this scale does not define, or a REUSED_CODE_MARK code without the column
    the release that emits it always writes (a pre-0.10.0 trunk 4c). False for a frame with no `evidence_level`."""
    if "evidence_level" not in frame.columns:
        return False
    if any(c in frame.columns for c in RESERVED_OLD_COLUMNS):
        return True
    text = frame["evidence_level"].astype(object)
    lettered = text.notna() & text.astype(str).str.strip().ne("")
    letters = set(text[lettered].astype(str).str.strip())
    if letters - set(LEVEL_ORDER) - set(BUCKETS):
        return True
    return any(code in letters and mark not in frame.columns for code, mark in REUSED_CODE_MARK.items())


def for_output(levels: pd.DataFrame) -> pd.DataFrame:
    """A level frame as a table writes it: without the INTERNAL_COLUMNS."""
    return levels.drop(columns=[c for c in INTERNAL_COLUMNS if c in levels.columns])


def claim_class(level) -> str:
    """The claim a level supports (`CLAIM_OF`); a missing or unknown level reads tentative."""
    if level is None or (not isinstance(level, str) and pd.isna(level)):
        return "tentative"
    return CLAIM_OF.get(str(level).strip(), "tentative")


def summarize(levels) -> dict:
    """{level: n} over LEVELS + BUCKETS, in that order, zeros dropped (``NA``
    counted from the literal token; a NaN level is no level). An emitter of a new code adds it to LEVELS."""
    counts = pd.Series(levels, dtype=object).dropna().astype(str).value_counts()
    return {k: int(counts[k]) for k in LEVELS + BUCKETS if k in counts.index and counts[k]}


def summarize_claims(claims) -> dict:
    """{claim: n} over the four claims and the two buckets, in that order, zeros kept."""
    counts = pd.Series(claims, dtype=object).dropna().astype(str).value_counts()
    return {k: int(counts.get(k, 0)) for k in CLAIM_KEYS}
