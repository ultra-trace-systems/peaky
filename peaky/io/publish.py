"""Publish a peaky ledger into Mascope's peak-assignment run ledger.

peaky reads peaks out of Mascope and writes its ledgers as local files. This
module closes that loop: it translates a finished ledger into Mascope's run
import contract and uploads it, so a peaky run lands in the same store the
in-app engine writes to -- run selector, peak inspector, batch overview,
verification loop -- instead of one researcher's filesystem.

    Mascope peaks --(SDK read)--> peaky ledger --(publish)--> Mascope run ledger

The endpoint is ``POST /api/peak-assignments/sample/{id}/runs/import``. It
accepts a complete, externally computed run for one sample, assembled over one
or more requests. This module owns the whole client side of that protocol: the
column translation, the local pre-validation that turns a server 422 into a
message naming the offending rows before anything is uploaded, and the chunked
upload with its offset bookkeeping.

Three things about the contract drive most of the code here, and each is a place
a naive field-for-field mapping is silently wrong:

1. **The tier is not peaky's tier.** peaky tiers mechanically -- window
   uniqueness, corroboration, degeneracy, oxygen count (``assignment/tiers.py``)
   -- while Mascope requires a row's tier to be the one its *evidence*
   (``fit x chemical plausibility``) falls in under the run's declared
   ``tier_bands``, and recomputes that product server-side to check. The two
   agree only by accident, and a single disagreeing row is a 422 that rejects
   the whole import. So publish DERIVES the published tier from the declared
   bands and carries peaky's own verdict through as inspector detail under
   ``provenance.engine_provenance``. Nothing is lost; the ledger column just
   means what Mascope's column means.

2. **Vocabularies differ where the docs say they do not.** peaky's
   ``unexplained`` role is Mascope's ``unassigned``; peaky's ``Assigned`` /
   ``Candidate`` tiers are capitalized where Mascope's are not (only the
   lowercase legacy ``identified`` is aliased server-side).

3. **Not every ledger row is publishable.** Composite de-blending invents
   synthetic sub-peaks that exist in no Mascope peak file, and every
   ``sample_peak_id`` must exist in the sample or the import is refused.

Reserved provenance keys (``p_correct``, ``calibration``, ``corroboration``) are
stripped by the server at the top level of an imported blob, because the app
renders them as its own calibrated judgement. peaky's numbers therefore go under
``provenance.engine_provenance``, which the server stores verbatim and never
interprets -- that is what makes an in-app run and a peaky run comparable.

Only :func:`publish` touches the network; everything above it is pure and is
tested offline in ``tests/test_publish.py``.
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

__version__ = "0.2.0"  # 0.2.0: mechanism_names / profile_channels_of (a profile-only [M]-. resolves only for the run whose profile opened it: input.profile_channels of the run manifest first, then the recorded stats, then the reagent name through profiles.resolve, composed names included); an ion-only row and its children publish no mechanism (build_rows, build_batch_rows)

# --------------------------------------------------------------------------- #
# the server's contract, mirrored
# --------------------------------------------------------------------------- #
#: Engine name stamped on every run this module publishes. Mascope reserves its
#: own identities ('mascope', 'mascope-copy') and refuses them from a client;
#: retention budgets runs per (sample, engine), so this names the ENGINE and
#: never the build -- the version goes in `engine_version`.
ENGINE = "peaky"

#: Rows one request may carry (the server's MAX_IMPORT_ROWS_PER_REQUEST). The
#: create response echoes the deployment's effective cap, which is authoritative
#: and may be lower; this is only what the first request has to guess with.
MAX_ROWS_PER_REQUEST = 1000

#: Byte ceiling on one request body (the server's MAX_IMPORT_BODY_BYTES). Rows
#: differ in size by an order of magnitude depending on whether they carry
#: `alternatives`/`provenance`, so chunks are sized by serialized bytes as well
#: as by row count -- the row cap is the ceiling, not the target.
MAX_BODY_BYTES = 5 * 1024 * 1024

#: Byte ceiling on `config` and on `calibration` (the server's
#: MAX_IMPORT_JSON_BYTES). Both are re-served on every run listing, which is a
#: hot path, so both are capped.
MAX_JSON_BYTES = 64 * 1024

#: Mascope's tier vocabulary, most confident first.
TIER_ASSIGNED = "assigned"
TIER_CANDIDATE = "candidate"
TIER_BELOW_ASSIGNABILITY = "below_assignability"
TIER_UNASSIGNED = "unassigned"

#: Mascope's role vocabulary for an imported row.
IMPORT_ROLES = ("M0", "iso_child", "reagent", "artifact", "unassigned")

#: peaky role -> Mascope role. Only one name actually moves: peaky calls the
#: residual 'unexplained', Mascope calls it 'unassigned'. The rest are shared.
ROLE_MAP = {
    "unexplained": "unassigned",
    "M0": "M0",
    "iso_child": "iso_child",
    "reagent": "reagent",
    "artifact": "artifact",
}

#: peaky's own report tier -> Mascope's vocabulary, for the `engine_tier`
#: column. peaky capitalizes and has used two spellings for the top tier
#: (`Identified` before it was `Assigned`); Mascope's vocabulary is lower-case
#: and aliases only the lower-case legacy word, so both are mapped here rather
#: than left to the server. A row peaky did not tier maps to nothing and
#: publishes as null: peaky tiers committed M0 assignments only, and silence is
#: not a verdict.
ENGINE_TIER_MAP = {
    "assigned": TIER_ASSIGNED,
    "identified": TIER_ASSIGNED,
    "candidate": TIER_CANDIDATE,
    "below assignability": TIER_BELOW_ASSIGNABILITY,
    "below_assignability": TIER_BELOW_ASSIGNABILITY,
    "unassigned": TIER_UNASSIGNED,
}

#: The in-app engine's own bands, on the evidence scale. Publishing under these
#: is what makes a peaky tier mean the same thing as an in-app tier on the same
#: sample, which is the point of putting both runs in one store. Overridable,
#: because they are run config rather than an engine constant.
DEFAULT_TIER_BANDS = {"assigned": 0.75, "candidate": 0.45}

#: Provenance keys the server strips from an imported blob because the app
#: presents the values it derives from them as its own calibrated judgement.
#: Mirrored here so a dry run reports the stripping instead of the user
#: discovering it as a silently empty column after the fact.
RESERVED_PROVENANCE_KEYS = ("p_correct", "calibration", "corroboration")

#: Widths of the `peak_assignment` columns an imported row lands in. Enforced
#: locally so an over-long string is named here rather than 422-ing an upload
#: that may already be several chunks in.
_MAX_LENGTHS = {
    "sample_peak_id": 20,
    "assigned_formula": 256,
    "ion_formula": 4096,
    "ionization_mechanism_id": 16,
    "isotope_label": 64,
    "isotope_formula": 256,
    "target_compound_id": 16,
    "target_ion_id": 16,
    "owner_sample_peak_id": 20,
}


class PublishError(RuntimeError):
    """A ledger that cannot be published as it stands, or a refused upload."""


# --------------------------------------------------------------------------- #
# evidence and tiering -- mirrors of the server's own functions
# --------------------------------------------------------------------------- #
def _load_plausibility() -> Callable[[str], float] | None:
    """The server's chemical-plausibility function, when this install has it.

    Evidence is ``fit x formula_plausibility(assigned_formula)`` and the server
    recomputes it from the formula on every row, so publishing a coherent tier
    means computing the same product with the same function. It lives in
    `mascope_tools`, exported since the release the dependency floor names
    (2026.9.30), so a fresh install has it; the guard stays for an environment
    that resolved the dependency before the floor moved.

    :return: The plausibility function, or None when unavailable.
    """
    try:
        from mascope_tools.composition.heuristic_filter import formula_plausibility
    except ImportError:
        return None
    return formula_plausibility


#: Resolved once: it is a pure function and the import is the expensive part.
PLAUSIBILITY = _load_plausibility()

#: True when tiers can be derived exactly as the server will check them.
EXACT_PLAUSIBILITY = PLAUSIBILITY is not None

PLAUSIBILITY_UNAVAILABLE_NOTE = (
    "mascope_tools.composition.heuristic_filter.formula_plausibility is not "
    "available in this environment, so the tier PREVIEW below assumes a "
    "plausibility of 1.0 and will read high for a row whose formula the server "
    "weighs down. Nothing is at risk: the tier is derived server-side from the "
    "evidence and this preview is not published. Upgrade mascope-tools to a "
    "release exporting formula_plausibility for an exact preview."
)


def _finite(value: Any) -> float | None:
    """A float the server will accept, or None.

    The server sets ``allow_inf_nan=False`` on every float an imported row
    carries, and pandas hands out NaN for every empty cell in a CSV, so this is
    the funnel every numeric column goes through. Non-finite is None rather than
    an error: a missing score is ordinary ledger content, and the tier rules
    below have a documented answer for it.

    :param value: A cell from the ledger frame.
    :return: The value as a finite float, or None.
    """
    if value is None or value is pd.NA:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def evidence_for(fit_score: float | None, formula: str | None) -> float | None:
    """Evidence for a committed formula: ``fit x plausibility``.

    A mirror of the server's ``engine.evidence_for``, including its rounding and
    its fail-open behaviour, so a locally derived tier matches the one the
    server's coherence check computes. Plausibility is a pure function of the
    formula, so nothing here has to be declared or trusted -- it is recomputed
    on both sides from the same string.

    Fails open at plausibility 1.0 when the formula is absent, unparseable, or
    when this install cannot compute plausibility at all
    (:data:`EXACT_PLAUSIBILITY`); in the last case the caller is warned, because
    failing open is safe for the server's own check but can tier a row too high
    here.

    :param fit_score: The row's fit score, or None.
    :param formula: The committed neutral formula, or None.
    :return: The evidence, or None when there is no fit score to weigh.
    """
    fit = _finite(fit_score)
    if fit is None:
        return None
    if not formula:
        return fit
    if PLAUSIBILITY is None:
        # Still ROUNDED, because the server rounds every formula-bearing row and
        # the rounding is not cosmetic at a band edge: a fit of 0.7499873 is
        # 0.75 to the server, which is 'assigned' under a 0.75 band, while the
        # bare value is 'candidate'. Dropping the round here disagreed with the
        # server on exactly such a row and would have 422-ed the whole import.
        return round(fit, 4)
    try:
        return round(fit * float(PLAUSIBILITY(formula)), 4)
    except Exception:  # plausibility must never decide whether a row publishes
        return fit


def tier_for_evidence(
    evidence: float | None,
    *,
    candidate_threshold: float,
    assigned_threshold: float,
) -> str:
    """Map evidence onto a tier under the declared bands.

    A mirror of the server's ``engine.tier_for_evidence``, down to the
    ``evidence <= 0`` guard that lands a zero at 'below_assignability' even
    under a zero candidate band. Keyword-only for the same reason it is there:
    the two thresholds are the same type in the opposite order to their names,
    and a positional call written in band order silently inverts them.

    :param evidence: The row's evidence, or None.
    :param candidate_threshold: Evidence at or above which a row is 'candidate'.
    :param assigned_threshold: Evidence at or above which a row is 'assigned'.
    :return: The tier this evidence earns.
    """
    if evidence is None or not np.isfinite(evidence) or evidence <= 0:
        return TIER_BELOW_ASSIGNABILITY
    if evidence >= assigned_threshold:
        return TIER_ASSIGNED
    if evidence >= candidate_threshold:
        return TIER_CANDIDATE
    return TIER_BELOW_ASSIGNABILITY


def derive_tier(
    fit_score: float | None,
    formula: str | None,
    role: str,
    bands: dict[str, float],
) -> str:
    """The tier to publish for one row.

    Banded whenever there is a fit score to band. Without one the server admits
    exactly two tiers and this picks between them the way the in-app engine
    writes them: a peak nothing was proposed for is 'unassigned', while a row
    that committed a formula but has no usable score is 'below_assignability'.
    Neither is a claim about confidence, which is why the server accepts both.

    :param fit_score: The row's fit score, or None.
    :param formula: The row's committed neutral formula, or None.
    :param role: The row's Mascope role.
    :param bands: The declared evidence-scale bands.
    :return: A tier coherent with the evidence under these bands.
    """
    evidence = evidence_for(fit_score, formula)
    if evidence is None:
        return TIER_BELOW_ASSIGNABILITY if formula else TIER_UNASSIGNED
    return tier_for_evidence(
        evidence,
        candidate_threshold=bands["candidate"],
        assigned_threshold=bands["assigned"],
    )


def normalize_bands(bands: dict[str, float] | None) -> dict[str, float]:
    """Validate and normalise declared tier bands.

    Accepts the legacy ``identified`` spelling of the top band, which the server
    also accepts, so a config written against the older vocabulary keeps working
    without a version negotiation.

    :param bands: Declared bands, or None for the in-app defaults.
    :return: Bands under the current spellings.
    :raises PublishError: If a band is missing, non-numeric or out of order.
    """
    raw = dict(DEFAULT_TIER_BANDS if bands is None else bands)
    if "identified" in raw and "assigned" not in raw:
        raw["assigned"] = raw.pop("identified")
    raw.pop("identified", None)
    missing = [k for k in ("assigned", "candidate") if k not in raw]
    if missing:
        raise PublishError(f"tier_bands is missing {', '.join(missing)}")
    out = {}
    for key in ("assigned", "candidate"):
        value = _finite(raw[key])
        if value is None:
            raise PublishError(f"tier_bands['{key}'] is not a finite number")
        out[key] = value
    if out["assigned"] < out["candidate"]:
        raise PublishError(
            f"tier_bands assigned ({out['assigned']}) is below candidate "
            f"({out['candidate']}); the assigned band is the stricter one"
        )
    return out


# --------------------------------------------------------------------------- #
# intensity: which quantity Mascope expects for this sample
# --------------------------------------------------------------------------- #
def resolve_instrument_type(instrument_name: str) -> str | None:
    """Classify an instrument name as 'orbi' or 'tof'.

    A port of ``mascope_file.name.resolve_instrument_type`` (peaky does not
    depend on mascope-file). Returns None rather than raising, because an
    unclassifiable name is answered by asking the user, not by guessing.

    :param instrument_name: Instrument name.
    :return: 'orbi', 'tof', or None when unresolved.
    """
    name = (instrument_name or "").lower()
    if "orbi" in name:
        return "orbi"
    if "tof" in name or "api" in name:
        return "tof"
    return None


def instrument_type_from_filename(filename: str) -> str | None:
    """Classify a sample file the way Mascope does: the name up to the first
    underscore is the instrument.

    :param filename: Sample file name.
    :return: 'orbi', 'tof', or None when unresolved.
    """
    return resolve_instrument_type((filename or "").split("_")[0])


def intensity_column_for(sample: dict | None) -> tuple[str, str]:
    """The ledger column holding the intensity Mascope expects for this sample.

    Not the importer's choice: the in-app engine supplies peak HEIGHTS for
    Orbitrap files and peak AREAS for TOF files, the value lands on the batch
    occurrence that scales this sample's consensus vote, and the batch peak's
    declared unit is derived independently from the file's instrument type.
    Supplying the other quantity leaves the stored number disagreeing with the
    label above it and shifts the sample's weight against its peers -- silently,
    since nothing on either side can detect the swap.

    Which is exactly why an unclassifiable sample raises instead of defaulting:
    the failure this guards against is invisible once it happens.

    :param sample: The sample record from the API, or None.
    :return: The ledger column to read, and the instrument type it came from.
    :raises PublishError: If the instrument type cannot be resolved.
    """
    record = sample or {}
    kind = None
    if record.get("instrument"):
        kind = resolve_instrument_type(str(record["instrument"]))
    if kind is None and record.get("filename"):
        kind = instrument_type_from_filename(str(record["filename"]))
    if kind is None:
        raise PublishError(
            "cannot tell whether this sample is Orbitrap or TOF, and the two "
            "take different intensities (heights for Orbitrap, areas for TOF). "
            "Publishing the wrong one silently mis-weights this sample in the "
            "batch overview, so pass --intensity height|area explicitly."
        )
    return ("area" if kind == "tof" else "height"), kind


# --------------------------------------------------------------------------- #
# ledger -> import rows
# --------------------------------------------------------------------------- #
def _text(value: Any) -> str | None:
    """A trimmed string, or None for anything empty or missing."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    text = str(value).strip()
    return text or None


def _json_cell(value: Any) -> Any:
    """Decode a ledger cell that holds JSON text, or pass a live object through.

    A ledger round-trips through CSV, so `alternatives` arrives as a string on a
    frame read from disk and as a list on one held in memory. Undecodable text
    is dropped rather than published: it is inspector detail, and no part of it
    is worth failing an import over.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (list, dict)):
        return value
    text = _text(value)
    if text is None:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


#: peaky's own keys on an alternative entry, kept but moved aside so the entry
#: reads as Mascope's shape at the top level.
_ALTERNATIVE_ENGINE_KEYS = ("adduct", "ion_score", "raw_score", "eff_score", "ppm")


def _alternatives(value: Any) -> list | None:
    """peaky's runner-up list, in the shape the peak inspector reads.

    The two engines name this field's contents differently and only one of them
    is the one the app renders. Mascope writes ``assigned_formula`` per entry;
    peaky writes ``formula``. Published verbatim, every close alternative shows
    as "?" in the inspector - the formula is there, under a name nothing looks
    for. This is the one place the "compatibility is by construction" claim does
    not hold, because `alternatives` is opaque JSON that no schema validates, so
    nothing refuses the mismatch and it surfaces as a blank instead of an error.

    ``source`` is set to 'untargeted' to match the row itself: it says which kind
    of search produced the candidate, and peaky's grid search is the untargeted
    one. It also makes the entry eligible for the inspector's score-on-request
    path, which needs a formula-only alternative carrying no ion or target id.

    Plausibility is deliberately absent rather than guessed: it is this server's
    reading of the chemistry, and the inspector renders a dash for an entry that
    has none, which is the honest answer for a candidate peaky never weighed.

    :param value: The ledger cell, JSON text or a live list.
    :return: Entries in Mascope's shape, or None.
    """
    entries = _json_cell(value)
    if not isinstance(entries, list):
        return None
    out = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        formula = _text(entry.get("formula") or entry.get("assigned_formula"))
        if formula is None:
            continue
        engine_detail = {
            key: _sanitize(entry[key])
            for key in _ALTERNATIVE_ENGINE_KEYS
            if entry.get(key) is not None
        }
        mapped: dict[str, Any] = {"assigned_formula": formula, "source": "untargeted"}
        if engine_detail:
            mapped["engine_provenance"] = engine_detail
        out.append(mapped)
    return out or None


def _sanitize(value: Any) -> Any:
    """Recursively replace non-finite floats with None.

    The whole payload goes through this before upload. NaN reaches JSON from two
    directions -- every empty cell pandas parses, and peaky's own manifest,
    which is written with the stdlib's NaN-permitting encoder -- and the server
    rejects both on floats it validates while a NaN inside an opaque blob is
    stored and then breaks the *read* of the whole run.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        return _sanitize(value.item())
    if isinstance(value, np.ndarray):
        return [_sanitize(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if value is pd.NA or value is None:
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


#: Ledger columns carried through to `provenance.engine_provenance` -- peaky's
#: own judgement, kept under a name of its own so it survives beside Mascope's
#: rather than being mistaken for it (or stripped as a reserved key).
_ENGINE_PROVENANCE_COLUMNS = (
    "tier",
    "tier_reason",
    "confidence",
    "adduct",
    "eff_score",
    "eff_margin",
    "tied",
    "candidate_density",
    "composite_note",
    "degeneracy_density",
    "degeneracy_note",
    "assigned_fraction",
    "pass_no",
    "method",
    "locked",
    "anchor_peak_id",
    "series_unit",
    "commentary",
    "isotopologues",
    "below_assignability",
    # the lead half of the old flag (C19(c)): unsupported, not contradicted
    "tentative_lead",
    # ... and the setter that made the row a lead (C11+b, ledger.LEAD_SETTERS)
    "lead_by",
    # the evidence level (docs/EVIDENCE_LEVELS.md): what the evidence behind the
    # formula is worth on the evidence scale, and why -- evidence.COLUMNS: the
    # level, its reasons, what would lift it, the competitors left, the tags,
    # the context-list entries and how those lists were activated
    "evidence_level",
    "evidence",
    "would_lift",
    "competitors_left",
    "tags",
    "context",
    "context_source",
    # the claim the level supports: identified / neutral / ion / tentative, or
    # the reagent / not-assessed bucket. Never routed into a tier field --
    # ENGINE_TIER_MAP reads the legacy tier spelling 'Identified' as Assigned,
    # which is not this
    "claim",
    "iso_match_score",
    "compound_score",
    "dbe",
    "sparsity",
)


def _engine_provenance(row: pd.Series, engine_tier: str | None) -> dict:
    """peaky's reasoning for this row, for the peak inspector.

    The VERDICT now has a column of its own (`engine_tier`), so this blob is the
    explanation rather than the answer: the tier reason, the confidence label,
    the arbitration numbers and the commentary that say *why* peaky landed
    where it did. The mapped verdict is repeated here under peaky's own
    spelling, because the blob is also what survives an export and a reader
    should not have to join it back to a column to make sense of it.
    """
    out: dict[str, Any] = {"engine": ENGINE}
    for column in _ENGINE_PROVENANCE_COLUMNS:
        if column not in row.index:
            continue
        value = _sanitize(row[column])
        if value is None or value == "":
            continue
        out[column] = value
    if "tier" in out:
        out["peaky_tier"] = out.pop("tier")
    if engine_tier is not None:
        out["engine_tier"] = engine_tier
    return out


def profile_channels_of(record: dict | None) -> frozenset:
    """The profile-only channels (io_mascope.PROFILE_ONLY_ADDUCTS) a run opened as
    its own analyte channels, read off the run's record: a batch run_manifest.json
    (`input.profile_channels`, written only when the run's profile opened one --
    read first, it holds for a composed or --reagent-config profile too), a
    single sample's manifest (`stats.profile_channels`, written by assign.run only
    when there is one), a batch's summary (each file's
    `per_file[*].profile_channels`), and, failing those, the recorded reagent name
    (`reagent` / `input.reagent`) resolved through profiles.resolve. Empty for
    every other run, and for a run with no (or an unreadable) record: the channel
    then publishes no mechanism, as it did before it was mapped."""
    from peaky.io import io_mascope as IO

    def _d(x):
        return x if isinstance(x, dict) else {}

    def _names(x):
        return {str(a) for a in x} if isinstance(x, (list, tuple, set, frozenset)) else set()

    rec = _d(record)
    inp = _d(rec.get("input"))
    found: set = _names(inp.get("profile_channels"))
    found |= _names(_d(rec.get("stats")).get("profile_channels"))
    per_file = rec.get("per_file")
    for s in (per_file if isinstance(per_file, (list, tuple)) else ()):
        found |= _names(_d(s).get("profile_channels"))
    name = rec.get("reagent") or inp.get("reagent")
    if name and not found:
        from peaky.chem import profiles as PR
        try:
            found |= {str(a) for a in PR.resolve(str(name)).adducts}
        except (KeyError, ValueError):
            pass                       # a name this install cannot resolve: nothing opened
    return frozenset(a for a in found if a in IO.PROFILE_ONLY_ADDUCTS)


def mechanism_names(adducts, *, profile_channels=frozenset()) -> dict:
    """{server mechanism name: adduct} to resolve for a ledger's adducts: every
    mapped adduct (io_mascope.ADDUCT_TO_MECH) except a profile-only one
    (PROFILE_ONLY_ADDUCTS) the run's own profile did not open
    (`profile_channels`, from `profile_channels_of`). [M]-. on a nitrate,
    bromide or iodide run is the cleanup's radical-anion relabel (or the ion-only
    line), never the run's channel: it publishes a null mechanism there, as it did
    before the negative fluoranthene profile mapped it. Both publish paths
    (`peaky publish`, `peaky publish-batch`) build their names here."""
    from peaky.io import io_mascope as IO

    opened = set(profile_channels or ())
    return {IO.ADDUCT_TO_MECH[a]: a for a in adducts
            if a in IO.ADDUCT_TO_MECH and (a not in IO.PROFILE_ONLY_ADDUCTS or a in opened)}


def _ion_only_peaks(frame) -> set:
    """The peak ids of a ledger's ion-only rows: an `ion_only:` method, or an
    `ion_only_of` link (evidence.is_ion_only's two readings)."""
    out: set = set()
    if "peak_id" not in frame.columns:
        return out
    meth = frame["method"] if "method" in frame.columns else None
    link = frame["ion_only_of"] if "ion_only_of" in frame.columns else None
    for j, pid in enumerate(frame["peak_id"]):
        m = _text(meth.iloc[j]) if meth is not None else None
        k = _text(link.iloc[j]) if link is not None else None
        if (m is not None and m.startswith("ion_only:")) or k is not None:
            out.add(str(pid))
    return out


def build_rows(
    ledger: pd.DataFrame,
    *,
    intensity_column: str,
    bands: dict[str, float],
    mechanism_ids: dict[str, str] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Translate a peaky ledger into import rows.

    Pure: no network, no server state. Everything the server would refuse and
    that is knowable from the frame alone is either fixed here (vocabularies,
    non-finite floats, derived tiers) or reported in the summary so the caller
    can stop before uploading.

    :param ledger: A peaky ledger frame.
    :param intensity_column: 'height' or 'area' -- see :func:`intensity_column_for`.
    :param bands: Declared evidence-scale bands, already normalised.
    :param mechanism_ids: Optional adduct-notation -> mechanism id mapping. A
        supplied id must exist on the deployment and carry the sample's
        polarity, so an unmapped adduct sends null rather than a guess.
    :return: The rows, and a summary of what was translated and what was dropped.
    :raises PublishError: If the frame is missing columns an import needs.
    """
    required = {"peak_id", "mz", "role", intensity_column}
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise PublishError(
            f"ledger is missing required column(s): {', '.join(missing)}"
        )

    frame = ledger
    dropped_synthetic = 0
    if "synthetic" in frame.columns:
        synthetic = frame["synthetic"].fillna(False).astype(bool)
        dropped_synthetic = int(synthetic.sum())
        frame = frame[~synthetic]

    # A ledger levelled on a scale before the evidence scale carries pre-scale
    # columns or letters this scale does not define: EVERY letter of it publishes
    # as no level -- the ones both scales share too (an old 4a is not a 4a of
    # this scale) -- and the stored claim (read on the old scale) is re-read off
    # the level, so it reads tentative; never a pre-scale letter under the
    # current name.
    levels_before_scale = 0
    lettered = levelled_before_scale(frame)
    if lettered is not None:
        levels_before_scale = int(lettered.sum())
        frame = frame.assign(evidence_level=frame["evidence_level"].astype(object).where(~lettered, None))
        if "claim" in frame.columns:
            frame = frame.drop(columns=["claim"])
    # A ledger written before the claim column (C13) still carries the level the
    # claim is read off: its committed M0 rows publish the claim claim_class
    # derives, every other role none -- the rows a current run stamps.
    if "claim" not in frame.columns and "evidence_level" in frame.columns:
        from peaky.assignment import evidence as EV

        m0 = frame["role"].astype(str) == "M0"
        frame = frame.assign(claim=frame["evidence_level"].map(EV.claim_class).where(m0))
    # The level token NA (not assessed) is literal, and a ledger read with the
    # default CSV parser holds NaN in its place: the row's claim ("not
    # assessed") tells the two apart, so the level is published as written.
    if "claim" in frame.columns and "evidence_level" in frame.columns:
        from peaky.assignment import evidence as EV

        lost = frame["evidence_level"].isna() & frame["claim"].astype(object).eq(EV.CLAIM_NA)
        if lost.any():
            frame = frame.assign(
                evidence_level=frame["evidence_level"].astype(object).where(~lost, "NA")
            )

    # An iso_child publishes its owner's formula: Mascope models the family by
    # having the child carry the M0's committed formula, and the child's own
    # ledger row holds no formula of its own.
    formula_by_peak: dict[str, str] = {}
    if "neutral_formula" in frame.columns:
        for peak_id, formula in zip(frame["peak_id"], frame["neutral_formula"]):
            text = _text(formula)
            if text:
                formula_by_peak[str(peak_id)] = text

    # ...and its owner's adduct, for the same reason and from the same row. The
    # in-app engine writes the M0's ionization mechanism onto every child of the
    # family, so a child left without one is not "unknown" but a gap this
    # translation opened: peaky records the adduct once, on the M0 that was
    # arbitrated, and its children carry none of their own.
    adduct_by_peak: dict[str, str] = {}
    if "adduct" in frame.columns:
        for peak_id, adduct in zip(frame["peak_id"], frame["adduct"]):
            text = _text(adduct)
            if text:
                adduct_by_peak[str(peak_id)] = text

    # ION-ONLY rows (the nitrate profiles' [M]-. line beside a committed acid,
    # cleanup.commit_ion_only_electron_attachment) and their children publish NO
    # mechanism: their composition is pinned, their ionization process open. That
    # held by construction while [M]-. had no server mechanism; it joined the map
    # as the negative fluoranthene profile's analyte channel, so it is now said here.
    ion_only_peaks = _ion_only_peaks(frame)

    rows: list[dict] = []
    dropped_no_peak_id = 0
    unknown_roles: dict[str, int] = {}
    oversized: list[str] = []
    tier_counts: dict[str, int] = {}
    engine_tiers: dict[str, int] = {}
    disagreements = 0
    candidate_shown_assigned = 0
    role_counts: dict[str, int] = {}
    reserved_seen: set[str] = set()
    inherited_formulas = 0
    resolved_mechanisms = 0

    for _, row in frame.iterrows():
        peak_id = _text(row.get("peak_id"))
        if peak_id is None:
            dropped_no_peak_id += 1
            continue

        peaky_role = _text(row.get("role")) or "unexplained"
        role = ROLE_MAP.get(peaky_role)
        if role is None:
            unknown_roles[peaky_role] = unknown_roles.get(peaky_role, 0) + 1
            continue

        owner = _text(row.get("parent_peak_id")) if role == "iso_child" else None
        formula = _text(row.get("neutral_formula"))
        if formula is None and owner is not None:
            formula = formula_by_peak.get(owner)
            if formula is not None:
                inherited_formulas += 1

        # An iso_child is scored by how well it matches the predicted
        # isotopologue; an M0 by how well the ion pattern fits.
        fit = _finite(row.get("iso_match_score") if role == "iso_child" else None)
        if fit is None:
            fit = _finite(row.get("ion_score"))
        # fit_score carries a `ge=0, le=1` bound server-side; peaky's arbitration
        # scores can sit outside it, and a clamp would publish a number that is
        # not the one that was scored.
        if fit is not None and not (0.0 <= fit <= 1.0):
            fit = None

        # peaky's OWN verdict, published as `engine_tier`. Only M0 rows carry
        # one: peaky tiers committed assignments and says nothing about
        # isotopologue children, artifacts or the unexplained residual, and
        # null is the honest way to say so - the server treats absence as "no
        # verdict", not as agreement.
        engine_tier = ENGINE_TIER_MAP.get((_text(row.get("tier")) or "").lower())
        if engine_tier is not None:
            engine_tiers[engine_tier] = engine_tiers.get(engine_tier, 0) + 1

        # What the SERVER will tier this row, computed only to show the user
        # before anything is sent. It is deliberately NOT published: `tier` is a
        # pure function of the fit, the formula and the declared bands, all of
        # which the server holds, so sending it would be a second copy of the
        # server's own rule - and a copy that disagrees at a band edge refuses
        # the whole import. Omitted from the payload, the tier is derived
        # server-side and cannot disagree.
        predicted = derive_tier(fit, formula, role, bands)
        target_compound_id = _text(row.get("target_compound_id"))
        adduct = _text(row.get("adduct")) or (
            adduct_by_peak.get(owner) if owner is not None else None
        )
        ion_formula = _text(row.get("ion_formula"))
        mechanism_id = (mechanism_ids or {}).get(adduct) if adduct else None
        if peak_id in ion_only_peaks or (owner is not None and owner in ion_only_peaks):
            mechanism_id = None
        if mechanism_id is not None:
            resolved_mechanisms += 1

        provenance = {"engine_provenance": _engine_provenance(row, engine_tier)}
        supplied = _json_cell(row.get("provenance"))
        if isinstance(supplied, dict):
            for key, value in supplied.items():
                if key in RESERVED_PROVENANCE_KEYS:
                    reserved_seen.add(key)
                    continue
                provenance.setdefault(key, _sanitize(value))

        record = {
            "sample_peak_id": peak_id,
            "sample_peak_mz": _finite(row.get("mz")),
            "sample_peak_intensity": _finite(row.get(intensity_column)),
            "sample_peak_tof": None,
            "role": role,
            "assigned_formula": formula,
            "ion_formula": ion_formula,
            "ionization_mechanism_id": mechanism_id,
            # An M0 row's isotope label is the string "M0", not nothing: that is
            # the in-app engine's convention and what the ledger's isotope
            # column renders. Left null, peaky's main peaks read as "-" beside
            # in-app rows that say M0 for the same thing. Children keep peaky's
            # own label (13C, 81Br, ...), which is the same vocabulary.
            "isotope_label": _text(row.get("iso_label"))
            or ("M0" if role == "M0" else None),
            # And the M0's own isotopologue formula is its ion formula - the
            # isotopologue a main peak stands for is the unlabelled one.
            "isotope_formula": ion_formula if role == "M0" else None,
            "source": "database" if target_compound_id else "untargeted",
            "fit_score": fit,
            "mz_error_ppm": _finite(row.get("ppm_error")),
            "abundance_error": None,
            # No `tier`: the server derives it. See `predicted` above.
            "engine_tier": engine_tier,
            "target_compound_id": target_compound_id,
            "target_ion_id": _text(row.get("target_ion_id")),
            "owner_sample_peak_id": owner,
            "alternatives": _alternatives(row.get("alternatives")),
            "provenance": provenance,
        }

        if record["sample_peak_mz"] is None or record["sample_peak_intensity"] is None:
            # Both are non-nullable server-side; a row without them is not a
            # measurement, so it is dropped rather than sent to be refused.
            dropped_no_peak_id += 1
            continue

        for field, limit in _MAX_LENGTHS.items():
            value = record.get(field)
            if isinstance(value, str) and len(value) > limit:
                oversized.append(f"{peak_id}.{field} ({len(value)} > {limit})")

        rows.append(record)
        tier_counts[predicted] = tier_counts.get(predicted, 0) + 1
        role_counts[role] = role_counts.get(role, 0) + 1
        if engine_tier is not None and engine_tier != predicted:
            disagreements += 1
        # The disagreement a reader of Mascope's own tier column cannot see:
        # peaky holds the row Candidate, Mascope's banding will call it assigned.
        if engine_tier == TIER_CANDIDATE and predicted == TIER_ASSIGNED:
            candidate_shown_assigned += 1

    summary = {
        "rows": len(rows),
        "by_predicted_tier": tier_counts,
        "by_engine_tier": engine_tiers,
        "engine_tier_disagreements": disagreements,
        # rows peaky holds Candidate that Mascope's derived tier will show as
        # 'assigned' (a subset of the disagreements)
        "candidate_shown_assigned": candidate_shown_assigned,
        "by_role": role_counts,
        "intensity_column": intensity_column,
        "dropped_synthetic": dropped_synthetic,
        "dropped_incomplete": dropped_no_peak_id,
        "unknown_roles": unknown_roles,
        "oversized": oversized,
        "inherited_formulas": inherited_formulas,
        "resolved_mechanisms": resolved_mechanisms,
        "reserved_provenance_dropped": sorted(reserved_seen),
        "exact_plausibility": EXACT_PLAUSIBILITY,
        # rows of a ledger levelled before the evidence scale: every level letter
        # published as no level (their claim read on this scale: tentative)
        "levels_before_scale": levels_before_scale,
    }
    return rows, summary


def validate_rows(rows: list[dict]) -> list[str]:
    """Check locally everything the server checks that does not need the sample.

    Peak existence is the one payload-wide rule that genuinely needs the server,
    so it is not here. The rest are caught before the first byte is uploaded --
    which matters because a refusal mid-assembly leaves an `importing` run
    holding the sample until it is abandoned or aged out.

    :param rows: Translated import rows.
    :return: Human-readable problems; empty when the payload is publishable.
    """
    problems: list[str] = []
    if not rows:
        return ["the ledger produced no publishable rows; a run with no rows is refused"]

    seen: dict[str, int] = {}
    for row in rows:
        peak_id = row["sample_peak_id"]
        seen[peak_id] = seen.get(peak_id, 0) + 1
    duplicates = sorted(p for p, n in seen.items() if n > 1)
    if duplicates:
        shown = ", ".join(duplicates[:5])
        more = f" (+{len(duplicates) - 5} more)" if len(duplicates) > 5 else ""
        problems.append(
            f"{len(duplicates)} peak(s) carry more than one row: {shown}{more}. "
            "A run holds at most one assignment per peak."
        )

    owned = {r["sample_peak_id"] for r in rows if r.get("owner_sample_peak_id")}
    for row in rows:
        owner = row.get("owner_sample_peak_id")
        if owner and row["role"] != "iso_child":
            problems.append(
                f"{row['sample_peak_id']}: role '{row['role']}' carries an owner; "
                "only an iso_child may."
            )
        if owner and owner not in seen:
            problems.append(
                f"{row['sample_peak_id']}: owner {owner} is not in this import."
            )
        if owner and owner in owned:
            problems.append(
                f"{row['sample_peak_id']}: owner {owner} is itself an iso_child; "
                "the owner link is one level deep."
            )
        if row["role"] not in IMPORT_ROLES:
            problems.append(f"{row['sample_peak_id']}: unknown role '{row['role']}'")
    return problems


# --------------------------------------------------------------------------- #
# run-level payload
# --------------------------------------------------------------------------- #
def _capped(value: Any, field: str, log: Callable[[str], None]) -> dict | None:
    """Drop the biggest keys of an opaque blob until it fits the server's cap."""
    if value is None:
        return None
    blob = _sanitize(value)
    if not isinstance(blob, dict):
        blob = {"value": blob}
    size = len(json.dumps(blob, default=str).encode("utf-8"))
    if size <= MAX_JSON_BYTES:
        return blob
    kept = dict(blob)
    dropped = []
    by_size = sorted(
        kept,
        key=lambda k: len(json.dumps(kept[k], default=str).encode("utf-8")),
        reverse=True,
    )
    for key in by_size:
        if len(json.dumps(kept, default=str).encode("utf-8")) <= MAX_JSON_BYTES:
            break
        kept.pop(key)
        dropped.append(key)
    kept["_truncated"] = dropped
    log(
        f"[publish] {field} was {size} bytes, above the {MAX_JSON_BYTES}-byte "
        f"cap; dropped {', '.join(dropped)}"
    )
    return kept


def build_calibration(
    manifest: dict | None,
    *,
    note: str | None = None,
) -> dict:
    """The calibration disclosure that replaces the m/z verification gate.

    An import bypasses the server-side gate an in-app run passes, so the run
    records what it calibrated against instead -- and 'nothing' is a valid,
    and honest, answer. peaky calibrates its own mass axis per run rather than
    against Mascope's verified assignments, so that is what this says.

    :param manifest: The run manifest peaky wrote beside the ledger.
    :param note: Extra disclosure from the caller.
    :return: The calibration blob.
    """
    prescan = (manifest or {}).get("prescan") or {}
    disclosure: dict[str, Any] = {
        "provisional": True,
        "source": "engine",
        "verified_against_mascope": False,
        "description": (
            "peaky estimates the run's m/z offset from its own high-confidence "
            "commits; it does not use Mascope's verified-assignment calibration."
        ),
    }
    if isinstance(prescan, dict):
        for key in ("ppm_offset", "offset_ppm", "mz_offset_ppm", "ppm", "sigma_ppm"):
            value = _finite(prescan.get(key))
            if value is not None:
                disclosure[key] = value
    if note:
        disclosure["note"] = note
    return disclosure


def pattern_scoring_of(manifest: dict | None, sample_id: str | None = None) -> dict | None:
    """What the run says it scored this sample at, if it says.

    A batch manifest describes many samples, so it may carry the block keyed by
    sample id; a single run's manifest carries one. Returns None for a manifest
    written before runs recorded it, and the caller then measures it again from
    the sample rather than publishing a run that cannot say how it was judged.
    """
    block = (manifest or {}).get("pattern_scoring")
    if not isinstance(block, dict):
        return None
    if sample_id and sample_id in block and isinstance(block[sample_id], dict):
        return dict(block[sample_id])
    return None if "sigma_ppm" not in block else dict(block)


def build_config(
    manifest: dict | None,
    log: Callable[[str], None] = print,
    *,
    pattern_scoring: dict | None = None,
) -> dict:
    """The engine's run configuration, stored verbatim and never read.

    peaky's manifest is the natural carrier -- pass summaries, module versions
    and hashes make the run reproducible -- but it is unbounded and the server
    re-serves it on every run listing, so it is capped.

    `pattern_scoring` is the one part of it a reader does go looking for: the
    width, offset and window this sample's candidates were scored at, in the
    same keys the in-app engine stamps on its own runs. Two runs of one sample
    disagreeing is a different fact when they were judged at different widths,
    and neither run says so unless both record it.
    """
    config = dict(manifest or {})
    config.setdefault("engine", ENGINE)
    if pattern_scoring:
        config["pattern_scoring"] = dict(pattern_scoring)
        config.setdefault("score_version", pattern_scoring.get("score_version"))
    # The commit, at the top level where a reader looks rather than inside a
    # manifest the cap may drop. A published run says what scored it - version,
    # width, score version - and the commit is the last part of that answer;
    # without it a section of a plan has to assert what the store cannot show.
    commit = _engine_commit(manifest)
    if commit:
        config.setdefault("engine_commit", commit)
    return _capped(config, "config", log) or {"engine": ENGINE}


def _engine_commit(manifest: dict | None) -> str | None:
    """The commit that produced this run: the manifest's, else this checkout's."""
    git = ((manifest or {}).get("code") or {}).get("git") or {}
    commit = git.get("commit")
    if commit:
        return f"{commit}-dirty" if git.get("dirty") else str(commit)
    try:
        from peaky.reporting.provenance import git_info

        here = git_info(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if here.get("commit"):
            return f"{here['commit']}-dirty" if here.get("dirty") else here["commit"]
    except Exception:  # noqa: BLE001 - provenance must not fail a publish
        pass
    return None


def engine_version(manifest: dict | None) -> str:
    """peaky's version string for the run record.

    A single sample's manifest carries the module versions at the top; a batch
    run's carries them under `code`, and reading only the first shape published
    a batch run under a shorter version string than a single-sample one of the
    same code.
    """
    m = manifest or {}
    versions = m.get("module_versions") or (m.get("code") or {}).get(
        "module_versions"
    ) or {}
    try:
        from peaky import __version__ as pkg_version
    except Exception:  # noqa: BLE001 - version reporting must not fail a publish
        pkg_version = "unknown"
    assign_version = versions.get("assign") if isinstance(versions, dict) else None
    return f"{pkg_version}+assign{assign_version}" if assign_version else str(pkg_version)


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
def _row_bytes(row: dict) -> int:
    return len(json.dumps(row, default=str).encode("utf-8"))


def chunk_rows(
    rows: list[dict],
    *,
    max_rows: int = MAX_ROWS_PER_REQUEST,
    max_bytes: int = MAX_BODY_BYTES,
    envelope_bytes: int = 0,
) -> list[list[dict]]:
    """Split rows into request-sized chunks.

    Sized by serialized bytes as well as by row count: a row carrying
    `alternatives` and `provenance` is an order of magnitude larger than a slim
    one, so the row cap is the ceiling rather than the target. A single row over
    the byte budget still goes out alone -- the server's own error is a better
    answer than a client-side refusal to try.

    :param rows: Translated import rows, in payload order.
    :param max_rows: Rows one request may carry.
    :param max_bytes: Byte ceiling on one request body.
    :param envelope_bytes: Bytes the run-level fields take in the same body.
    :return: Chunks, in order.
    """
    budget = max(1024, max_bytes - envelope_bytes - 4096)
    chunks: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for row in rows:
        row_size = _row_bytes(row) + 1
        if current and (len(current) >= max_rows or size + row_size > budget):
            chunks.append(current)
            current, size = [], 0
        current.append(row)
        size += row_size
    if current:
        chunks.append(current)
    return chunks


# --------------------------------------------------------------------------- #
# upload
# --------------------------------------------------------------------------- #
def _post(client, sample_id: str, body: dict, timeout) -> dict:
    """POST one import request and return the state record from its envelope."""
    from mascope_sdk._http import http_post

    from peaky.io.io_mascope import transport_kwargs

    response = http_post(
        client.url,
        f"peak-assignments/sample/{sample_id}/runs/import",
        client.access_token,
        _sanitize(body),
        timeout=timeout,
        **transport_kwargs(client),
    )
    payload = response.json() or {}
    data = payload.get("data") or []
    if not data:
        raise PublishError(
            f"import response carried no state record: {payload!r}"
        )
    return data[0]


def publish(
    client,
    sample_id: str,
    rows: list[dict],
    *,
    tier_bands: dict[str, float],
    calibration: dict,
    config: dict,
    version: str,
    import_id: str | None = None,
    max_rows: int = MAX_ROWS_PER_REQUEST,
    timeout=(15, 300),
    log: Callable[[str], None] = print,
) -> dict:
    """Upload a translated ledger as one imported run.

    Assembles across as many requests as the payload needs. The first creates
    the run and returns its id plus the deployment's effective row cap; each
    later request carries the run id and a row OFFSET, which is what makes a
    retry safe -- the SDK retries POSTs on timeouts with no way to opt out, so a
    chunk the server applied but never acknowledged is re-sent, and the offset
    is what lets the server recognise it as a replay instead of duplicating
    rows. ``import_id`` covers the same hazard for the create, which has no
    offset to be idempotent about.

    :param client: A connected MascopeClient.
    :param sample_id: The sample this run belongs to.
    :param rows: Translated import rows.
    :param tier_bands: Declared evidence-scale bands.
    :param calibration: The calibration disclosure.
    :param config: The engine's opaque run configuration.
    :param version: The engine version string to stamp.
    :param import_id: Idempotency key; a fresh one starts a new run.
    :param max_rows: Rows per request to start with; the create response's
        ``max_rows_per_request`` lowers it when the deployment caps it tighter.
    :param timeout: Connect/read timeout for each request.
    :param log: Progress sink.
    :return: The final state record (run id, status, row count).
    :raises PublishError: If the server refuses the import.
    """
    from mascope_sdk._http import MascopeAPIError

    key = import_id or uuid.uuid4().hex
    envelope = {
        "engine": ENGINE,
        "engine_version": version,
        "tier_bands": tier_bands,
        "calibration": calibration,
        "config": config,
    }
    envelope_bytes = len(json.dumps(_sanitize(envelope), default=str).encode("utf-8"))
    chunks = chunk_rows(rows, max_rows=max_rows, envelope_bytes=envelope_bytes)
    log(
        f"[publish] {len(rows)} row(s) in {len(chunks)} request(s) "
        f"(import_id {key})"
    )

    run_id: str | None = None
    offset = 0
    state: dict = {}
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        body: dict[str, Any] = {
            "engine": ENGINE,
            "engine_version": version,
            "rows": chunk,
            "chunk": {
                "import_id": key,
                "index": offset,
                "complete": last,
            },
        }
        if run_id is None:
            # Run-level fields are required on the request that creates the run
            # and are pure weight on the rest.
            body["tier_bands"] = tier_bands
            body["calibration"] = calibration
            body["config"] = config
        else:
            body["chunk"]["run_id"] = run_id

        try:
            state = _post(client, sample_id, body, timeout)
        except MascopeAPIError as exc:
            raise PublishError(_upload_failure_message(exc, run_id, offset)) from exc

        run_id = state.get("peak_assignment_run_id") or run_id
        served_offset = state.get("rows")
        # The server's count is authoritative: it is what a replayed chunk
        # resynchronises from, and a client that trusts its own arithmetic
        # instead sends the next chunk at an offset the server calls a gap.
        offset = int(served_offset) if served_offset is not None else offset + len(chunk)
        cap = state.get("max_rows_per_request")
        if cap and index == 0 and cap < MAX_ROWS_PER_REQUEST and len(chunks) > 1:
            log(
                f"[publish] deployment caps requests at {cap} rows; "
                "re-chunking the remainder"
            )
            remaining = [r for c in chunks[index + 1:] for r in c]
            chunks = chunks[: index + 1] + chunk_rows(remaining, max_rows=int(cap))
        log(
            f"[publish]   request {index + 1}/{len(chunks)}: "
            f"{offset} row(s) staged, status {state.get('run_status')}"
        )

    if state.get("run_status") != "completed":
        raise PublishError(
            f"import finished with status {state.get('run_status')!r} rather than "
            f"'completed'; the run ({run_id}) is still assembling. Re-run with "
            f"--import-id {key} to resume, or delete it to release the sample."
        )
    return state


def _upload_failure_message(exc: Exception, run_id: str | None, offset: int) -> str:
    """Turn an SDK error into something a user can act on.

    A 409's body is deliberately not machine-readable, so recovery is by state
    rather than by parsing prose: an import that dies mid-assembly leaves a
    non-terminal run that refuses every later import AND in-app assign for the
    sample until it is deleted or aged out, and the way out is the run id.
    """
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    hint = ""
    if "already completed" in lowered:
        # Not a conflict with someone else's work: this import_id was already
        # published, and the server resolved it to that run rather than making a
        # second one. Re-running with the same key is how a resume is spelled,
        # so the fix is to stop asking for one.
        hint = (
            "\n  This import_id has already been published in full, so the server "
            "returned the run it made for it. Nothing was duplicated. To publish "
            "the ledger AGAIN as a new run, re-run without --import-id; to resume "
            "an interrupted upload, keep the id but do not re-run a finished one."
        )
    elif "409" in lowered or "conflict" in lowered:
        hint = (
            "\n  A 409 means the sample already has a run in flight -- either an "
            "in-app assignment, or an earlier import that never finished. Find it "
            "in the run selector (an assembling run is visible there) or via "
            "list_runs, then delete that run to release the sample."
        )
    elif "422" in lowered or "validation" in lowered:
        hint = (
            "\n  A 422 is a payload rule: the message names the offending rows. "
            "Peak existence is the usual one -- every sample_peak_id must belong "
            "to this sample, so check the ledger was computed for it."
        )
    elif "413" in lowered:
        hint = (
            "\n  A 413 came from the proxy, not the API: the request body exceeded "
            "its client_max_body_size. Publish with a smaller --max-rows."
        )
    where = (
        f" (run {run_id}, {offset} row(s) staged)" if run_id else " (no run created)"
    )
    return f"import refused{where}: {text}{hint}"


# --------------------------------------------------------------------------- #
# batch-level publish: a `peaky batch` run's merged ledger onto the BATCH ledger
# --------------------------------------------------------------------------- #
#: Rows one batch import may carry (the server's MAX_BATCH_IMPORT_ROWS). A
#: merged ledger is one row per m/z cluster, so this is a batch's whole result.
MAX_BATCH_ROWS = 5000

#: How far, in ppm, a merged m/z may sit from the batch peak it lands on. The
#: merged m/z is the mean of the representative files' raw readings; the batch
#: peak's is Mascope's frozen anchor. A few ppm covers both.
DEFAULT_BATCH_TOLERANCE_PPM = 5.0


def ion_formula_for(neutral: str, adduct: str) -> str | None:
    """The ion's formula for a (neutral, adduct) reading, signed as the ledger
    writes it (``C6H13O6+``); None when the adduct cannot be parsed.

    The merged ledger carries the neutral formula and the adduct but not the
    ion, which the per-file ledgers do; this is the fallback for a reading no
    per-file ledger happens to hold.
    """
    try:
        from peaky.assignment.passes.postprocess import _ion_formula_str

        composition = _ion_formula_str(neutral, adduct)
    except Exception:  # noqa: BLE001 - an unparseable adduct is a blank, not a crash
        return None
    if not composition:
        return None
    tail = str(adduct).strip()[-1:]
    return composition + (tail if tail in "+-" else "")


def _frame_record(axis: dict) -> bool:
    """Whether a run's ``batch_summary['mass_axis']`` applied a band-step frame
    (``batch.axisframe``: every sample item corrected on its own map), which
    :func:`load_batch_run` must put back per source item."""
    return (axis.get("wave") or {}).get("model") == "frame"


def load_batch_run(
    run_dir: str,
    *,
    tolerance_ppm: float = DEFAULT_BATCH_TOLERANCE_PPM,
    log: Callable[[str], None] | None = None,
) -> dict:
    """What a `peaky batch` run left on disk, for publishing.

    A run that corrected the batch's m/z axis has its merged m/z put back on the
    server's axis (``assign_batch.to_server_axis``). A run that applied a
    band-step frame (``batch_summary['mass_axis']['wave']['model'] ==
    'frame'``) corrected each sample item on its own map, so a merged row is
    put back by every source item named in its ``srcs`` column and the median
    taken; the spread between those inverses is counted, and a row whose spread
    exceeds half of ``tolerance_ppm`` -- it could land on a different batch
    peak depending on the source -- is warned about (``log``, else loguru).
    The record of that inverse is returned as ``axis_inverse`` (a frame run
    only). A run without a frame loads exactly as before.

    :param run_dir: The run's output directory.
    :param tolerance_ppm: The publish match tolerance (``--tolerance-ppm``); a
        frame row's inverses spread by more than half of it is warned about.
    :param log: Where the warnings go (default loguru).
    :return: ``merged`` (the merged ledger, its m/z back on the server's axis
        when the run corrected it), ``summary`` (``batch_summary.json``, or
        None), ``ion_formulas`` ((neutral, adduct) -> ion formula gathered from
        the per-file ledgers), ``root`` and, for a frame run, ``axis_inverse``.
    :raises PublishError: When the directory holds no merged ledger, or a frame
        run's merged ledger has no ``srcs`` column.
    """
    root = Path(run_dir).expanduser()
    merged_path = root / "merged_ledger.csv"
    if not merged_path.exists():
        raise PublishError(
            f"{run_dir} holds no merged_ledger.csv - point at a `peaky batch` "
            "output directory"
        )
    merged = pd.read_csv(merged_path)
    summary = None
    summary_path = root / "batch_summary.json"
    if summary_path.exists():
        # Written with the stdlib encoder, which emits bare NaN: parse permissively.
        summary = json.loads(
            summary_path.read_text(encoding="utf-8"), parse_constant=lambda _c: None
        )
    axis = (summary or {}).get("mass_axis") or {}
    axis_inverse: dict | None = None
    if axis.get("applied") and "mz" in merged.columns:
        # The run corrected the batch's m/z axis (`peaky batch --mass-axis`); the
        # server matches a row to its batch peak by m/z on ITS axis, so the
        # merged m/z goes back there first (a correction can exceed the match
        # tolerance: a lock model reaches several ppm).
        from peaky.batch.assign_batch import to_server_axis

        merged = merged.copy()
        if _frame_record(axis):
            # a band-step frame corrected each sample item on its own map: a
            # merged row goes back by its source items' maps (median), and a
            # row whose sources disagree by more than half the match tolerance
            # could land on another batch peak -- said, never silently moved
            if "srcs" not in merged.columns:
                raise PublishError(
                    f"{run_dir}: the run applied a band-step frame (one m/z map per "
                    "sample item), but its merged_ledger.csv has no `srcs` column to "
                    "put the rows back on the server's axis with"
                )
            stats: dict = {}
            merged["mz"] = to_server_axis(
                merged["mz"].to_numpy(dtype=float), axis, merged["srcs"].tolist(),
                log=log, stats=stats,
            )
            spread = np.asarray(stats.pop("spread_ppm", np.zeros(len(merged))), dtype=float)
            warn_ppm = 0.5 * float(tolerance_ppm)
            over = int((spread > warn_ppm).sum())
            axis_inverse = {**stats, "spread_warn_ppm": warn_ppm, "n_spread_over_warn": over}
            if over:
                msg = (
                    f"[publish-batch] {over} merged row(s) come back on the server's axis "
                    f"with their source items disagreeing by more than {warn_ppm:g} ppm "
                    f"(half the {float(tolerance_ppm):g} ppm match tolerance; the widest "
                    f"{stats.get('spread_ppm_max')} ppm): the median was sent, and such a "
                    "row may land on a different batch peak than one of its sources would"
                )
                if log is not None:
                    log(msg)
                else:
                    from loguru import logger

                    logger.warning(msg)
        else:
            merged["mz"] = to_server_axis(merged["mz"].to_numpy(dtype=float), axis)
    ion_formulas: dict[tuple[str, str], str] = {}
    per_file = root / "per_file"
    if per_file.is_dir():
        for path in sorted(per_file.glob("*_ledger.csv")):
            ledger = pd.read_csv(path)
            if not {"neutral_formula", "adduct", "ion_formula"} <= set(ledger.columns):
                continue
            for neutral, adduct, ion in zip(
                ledger["neutral_formula"], ledger["adduct"], ledger["ion_formula"]
            ):
                key = (_text(neutral), _text(adduct))
                value = _text(ion)
                if key[0] and key[1] and value:
                    ion_formulas.setdefault(key, value)
    out = {
        "merged": merged,
        "summary": summary,
        "ion_formulas": ion_formulas,
        "root": str(root),
    }
    if axis_inverse is not None:
        out["axis_inverse"] = axis_inverse
    return out


def build_batch_rows(
    merged: pd.DataFrame,
    *,
    mechanism_ids: dict[str, str] | None = None,
    ion_formulas: dict[tuple[str, str], str] | None = None,
    include_candidates: bool = False,
) -> tuple[list[dict], dict]:
    """Translate a merged batch ledger - one M0 per m/z cluster - into the
    batch import's rows.

    The server reads four things of a row: the m/z, the neutral formula, the
    ion formula and the adduct as this deployment's mechanism id. Everything
    else the merged ledger knows (tier, ion score, file count, jitter) is
    peaky's own reading and stays here: the server MEASURES the formula
    against every member of the batch peak it lands on, and a row without a
    mechanism id cannot be measured, so an unmappable adduct is reported.

    Because no verdict travels, a row peaky holds Candidate would land in the
    batch ledger indistinguishable from an Assigned one. By default only the
    merged rows peaky holds Assigned are sent; the rest are counted in
    ``held_back`` by peaky's tier, and ``include_candidates`` sends every row.

    :param merged: The merged ledger (``merged_ledger.csv``).
    :param mechanism_ids: Adduct notation -> mechanism id, as resolved against
        the deployment; an unmapped adduct sends null.
    :param ion_formulas: (neutral, adduct) -> ion formula from the per-file
        ledgers; a reading absent there is derived from the two.
    :param include_candidates: Send every merged row with a formula, whatever
        peaky's tier, instead of the Assigned rows only.
    :return: ``(rows, summary)``; the summary's ``by_tier`` counts the sent
        rows by peaky's tier and ``held_back`` the rows left out for theirs.
    :raises PublishError: When only Assigned rows are to be sent and the merged
        ledger carries no ``tier`` column to tell them apart.
    """
    if not include_candidates and "tier" not in merged.columns:
        raise PublishError(
            "the merged ledger carries no 'tier' column, so peaky's Assigned rows "
            "cannot be told from its Candidates; publish-batch sends Assigned rows "
            "only unless --include-candidates is given"
        )
    rows: list[dict] = []
    summary: dict[str, Any] = {
        "rows": 0,
        "dropped_no_formula": 0,
        "resolved_mechanisms": 0,
        "unresolved_adducts": Counter(),
        "derived_ion_formulas": 0,
        "include_candidates": bool(include_candidates),
        "by_tier": Counter(),
        "held_back": Counter(),
    }
    for _, row in merged.iterrows():
        formula = _text(row.get("neutral_formula"))
        mz = _finite(row.get("mz"))
        if not formula or mz is None or mz <= 0:
            summary["dropped_no_formula"] += 1
            continue
        tier = _text(row.get("tier")) or "untiered"
        if not include_candidates and ENGINE_TIER_MAP.get(tier.lower()) != TIER_ASSIGNED:
            summary["held_back"][tier] += 1
            continue
        summary["by_tier"][tier] += 1
        adduct = _text(row.get("adduct"))
        mechanism_id = (mechanism_ids or {}).get(adduct) if adduct else None
        if _text(row.get("ion_only_of")) is not None:
            mechanism_id = None              # an ion-only row: process open (build_rows)
        if adduct and mechanism_id is None:
            summary["unresolved_adducts"][adduct] += 1
        elif mechanism_id is not None:
            summary["resolved_mechanisms"] += 1
        ion_formula = _text(row.get("ion_formula"))
        if ion_formula is None and adduct:
            ion_formula = (ion_formulas or {}).get((formula, adduct))
            if ion_formula is None:
                ion_formula = ion_formula_for(formula, adduct)
                if ion_formula is not None:
                    summary["derived_ion_formulas"] += 1
        rows.append(
            {
                "mz": mz,
                "formula": formula,
                "ion_formula": ion_formula,
                "ionization_mechanism_id": mechanism_id,
            }
        )
    summary["rows"] = len(rows)
    for key in ("unresolved_adducts", "by_tier", "held_back"):
        summary[key] = dict(summary[key])
    return rows, summary


#: What of the batch summary travels as the run's config: the profile and the
#: parameters that produced the merged ledger, and its headline counts - not
#: the per-file statistics, which the server would re-serve on every listing.
BATCH_CONFIG_KEYS = (
    "reagent",
    "label",
    "context",
    "batch_name",
    "selection",
    "n_files",
    "sample_ids",
    "tol_ppm",
    "offsets_ppm",
    "merged_M0",
    "merged_tiers",
    "n_in_all_files",
    "n_single_file",
    "formula_disagreements",
    "claims",   # the claim tallies (the four claims + reagent + not assessed), beside merged_tiers
)


def levelled_before_scale(frame: pd.DataFrame) -> pd.Series | None:
    """The rows carrying a level letter when `frame` was levelled on a scale
    before the evidence scale (`scale.levelled_before_scale`: it carries an old
    level column, a letter this scale does not define, or a reused code -- the
    trunk 4c -- without the column of the release that emits it) -- every such
    letter reads as no level here, the shared ones included; None for a ledger
    on this scale (or with no level at all)."""
    if "evidence_level" not in frame.columns:
        return None
    from peaky.assignment.levels import scale as SC

    text = frame["evidence_level"].astype(object)
    lettered = text.notna() & text.astype(str).str.strip().ne("")
    if SC.levelled_before_scale(frame):
        return lettered
    return None


def batch_config(
    summary: dict | None,
    log: Callable[[str], None] = print,
    merged: pd.DataFrame | None = None,
    published_tiers: dict[str, int] | None = None,
) -> dict:
    """The batch run's config for the run record, capped like a manifest.

    A summary written before the claim tallies (C13) has no 'claims'; given the
    merged ledger, its merged tally is read off the rows' `claim`, or off their
    `evidence_level` through claim_class when the ledger predates that too. A
    merged ledger levelled before the evidence scale has no level of this scale
    (`levelled_before_scale`): its recorded tally (read on the old scale) is
    replaced by every row tentative, and `levels_before_scale` says how many
    letters were read so. `published_tiers` (the sent rows by peaky's tier,
    :func:`build_batch_rows`' ``by_tier``) is recorded as given: the rows
    themselves carry no verdict, so this is where the run says which of
    peaky's tiers it holds. The claims tally and `levels_before_scale`
    describe the whole merged ledger, not the subset `published_tiers` counts.
    """
    config = {k: summary[k] for k in BATCH_CONFIG_KEYS if summary and k in summary}
    if published_tiers is not None:
        config["published_tiers"] = dict(published_tiers)
    old = levelled_before_scale(merged) if merged is not None else None
    if old is not None:
        from peaky.assignment import evidence as EV

        config["claims"] = {"merged": EV.summarize_claims([EV.claim_class(None)] * len(merged))}
        config["levels_before_scale"] = int(old.sum())
    elif "claims" not in config and merged is not None:
        from peaky.assignment import evidence as EV

        if "claim" in merged.columns:
            config["claims"] = {"merged": EV.summarize_claims(merged["claim"])}
        elif "evidence_level" in merged.columns:
            config["claims"] = {
                "merged": EV.summarize_claims(merged["evidence_level"].map(EV.claim_class))
            }
    config.setdefault("engine", ENGINE)
    config.setdefault("pipeline", "batch")
    return _capped(_sanitize(config), "config", log) or {"engine": ENGINE}


def _batch_failure_message(exc: Exception, run_id: str | None) -> str:
    text = str(exc)
    if "409" in text:
        return (
            f"the server refused the import: {text}\n"
            "Another batch-level operation (a rebuild, a search, an import) is "
            "still rewriting this batch's ledger. Wait for it to finish - the run "
            "selector shows it - and publish again."
        )
    if "422" in text:
        return (
            f"the server refused the import: {text}\n"
            "The message names what it cannot honour - an unknown mechanism id "
            "or a reserved engine name. Rows with an unmappable adduct are fine "
            "(they publish with a null mechanism and are skipped as unmeasurable)."
        )
    if "413" in text:
        return (
            f"the server refused the body: {text}\n"
            "The proxy's body limit. A merged ledger this large is unusual; "
            "split it or raise client_max_body_size on the deployment."
        )
    where = f" (run {run_id} opened)" if run_id else ""
    return f"upload failed{where}: {text}"


def publish_batch(
    client,
    batch_id: str,
    rows: list[dict],
    *,
    version: str,
    config: dict,
    tolerance_ppm: float = DEFAULT_BATCH_TOLERANCE_PPM,
    wait: bool = True,
    poll_interval: float = 2.0,
    max_wait: float = 900.0,
    timeout=(15, 300),
    log: Callable[[str], None] = print,
) -> dict:
    """Upload translated batch rows as one batch run on the batch ledger.

    One request: the server validates, opens the run (snapshotting the ledger
    as it was) and returns it at once; the matching and the measurement run in
    the background. With ``wait`` the run is polled to its close and the
    closed record - ``completed`` with its ``summary``, or ``failed`` with its
    ``error`` - is returned.

    :param client: A connected MascopeClient.
    :param batch_id: The sample batch the run belongs to.
    :param rows: Translated rows (:func:`build_batch_rows`).
    :param version: The engine version string to stamp.
    :param config: The batch's record for the run (:func:`batch_config`).
    :param tolerance_ppm: How far a row's m/z may sit from its batch peak.
    :param wait: Poll until the run closes.
    :param poll_interval: Seconds between polls.
    :param max_wait: Seconds to poll before giving up (the run still finishes
        server-side).
    :param timeout: Connect/read timeout for each request.
    :param log: Progress sink.
    :return: The run record.
    :raises PublishError: If the server refuses the import, or the poll gives up.
    """
    from mascope_sdk._http import http_get, http_post

    from peaky.io.io_mascope import transport_kwargs

    if len(rows) > MAX_BATCH_ROWS:
        raise PublishError(
            f"{len(rows)} rows is more than one batch import carries "
            f"({MAX_BATCH_ROWS}); a merged ledger this large is unusual"
        )
    body = {
        "engine": ENGINE,
        "engine_version": version,
        "config": config,
        "mz_tolerance_ppm": tolerance_ppm,
        "rows": rows,
    }
    try:
        response = http_post(
            client.url,
            f"batch-peaks/batch/{batch_id}/runs/import",
            client.access_token,
            _sanitize(body),
            timeout=timeout,
            **transport_kwargs(client),
        )
    except Exception as exc:  # noqa: BLE001 - every refusal is reported the same way
        raise PublishError(_batch_failure_message(exc, None)) from exc
    data = (response.json() or {}).get("data") or []
    if not data:
        raise PublishError("import response carried no run record")
    run = data[0]
    run_id = run.get("batch_peak_run_id")
    log(f"[publish-batch] run {run_id} opened with {len(rows)} row(s); the server "
        "is matching and measuring them")
    if not wait:
        return run
    deadline = time.monotonic() + max_wait
    while True:
        time.sleep(poll_interval)
        try:
            listing = http_get(
                client.url,
                f"batch-peaks/batch/{batch_id}/runs",
                client.access_token,
                timeout=timeout,
                **transport_kwargs(client),
            ).json() or {}
        except Exception as exc:  # noqa: BLE001 - a poll may hit a transient
            log(f"[publish-batch] poll failed ({exc}); retrying")
            listing = {}
        latest = next(
            (r for r in (listing.get("data") or []) if r.get("batch_peak_run_id") == run_id),
            None,
        )
        if latest is not None and latest.get("status") != "running":
            return latest
        if time.monotonic() > deadline:
            raise PublishError(
                f"run {run_id} is still running after {max_wait:.0f} s; it finishes "
                "server-side - the batch's run selector shows it when it does"
            )
