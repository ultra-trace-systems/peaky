"""Rows a RECORD made, not a reading a pass scored: the markers the evidence scale keeps out of its level input.

A record (a batch-level re-read of a labelled pool, an evidence or unassigned record turned into a ledger row) is no
measurement of its own ion. The scale levels such a row as an ion-only reading: at most 4c, "ion formula only"
(`ion_only_why` 'record-made row'), and
out of the per-neutral pools in both directions (a guard, `evidence._measure`), and a merged-only row of this kind
never takes the level of a batch-level re-read (a guard, `evidence.stamp_merged`). A row is record-made when ANY of
the explicit markers says so:

  - ``admitted_by`` starts with ``r3:`` (the non-analyte batch stage's rows),
  - ``method`` starts with ``record:``,
  - ``evidence_record_id`` is non-empty (the id of the record that made the row).

A merged row a record made takes no level from the pooled pair of its ion either (`held_rows`): the pair was
measured on other rows; the record-made row keeps no level, its evidence `RECORD_HELD_TEXT` (or `RECORD_NOPAIR_TEXT`
where no pooled pair holds its ion: it is no batch-level re-read either).

Engine methods are never read as markers: an allow-list of engine prefixes would also catch the cluster, cleanup and
re-arbitration rows the passes write, and pull them out of other pairs' pools.
"""
from __future__ import annotations

import pandas as pd

RECORD_ADMITTED_PREFIX = "r3:"
RECORD_METHOD_PREFIX = "record:"
RECORD_ID_COLUMN = "evidence_record_id"
#: the evidence / would_lift of a record-made merged row whose ion a pooled pair holds
RECORD_HELD_TEXT = "record-made row: no level (its ion's pooled pair was measured on other rows)"
RECORD_HELD_LIFT = "record-made row: a record is no measurement of its own ion"
#: the evidence of a record-made merged row whose ion NO pooled pair holds (it is no batch-level re-read either)
RECORD_NOPAIR_TEXT = "record-made row: no level (a record is no measurement of its own ion; no pooled pair holds it)"


def _text(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series("", index=frame.index, dtype=object)
    s = frame[name]
    return s.where(s.notna(), "").astype(str).str.strip()


def record_origin(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of the rows a record made (any marker above); False on every row of a frame with none of the
    columns."""
    rid = _text(frame, RECORD_ID_COLUMN)
    return (_text(frame, "admitted_by").str.startswith(RECORD_ADMITTED_PREFIX)
            | _text(frame, "method").str.startswith(RECORD_METHOD_PREFIX)
            | ((rid != "") & ~rid.str.lower().isin(["nan", "<na>", "none"])))


def held_rows(frame: pd.DataFrame, made: pd.Series, pairs: pd.DataFrame | None) -> None:
    """The record-made guard on the merged ledger, in place: every record-made row (``made``) keeps no level. One whose
    (neutral_formula, adduct) a pooled pair holds gets the RECORD_HELD evidence; one no pair holds gets
    RECORD_NOPAIR_TEXT (it is no batch-level re-read, so not the no-pooled-pair text); both get RECORD_HELD_LIFT.
    Their level stays empty (the stamp never wrote it)."""
    if not len(frame) or not made.any():
        return
    keys = (set(zip(pairs["neutral_formula"].fillna("").astype(str), pairs["adduct"].fillna("").astype(str)))
            if pairs is not None and len(pairs) else set())
    n = _text(frame, "neutral_formula")
    a = _text(frame, "adduct")
    held = made & pd.Series([k in keys for k in zip(n, a)], index=frame.index)
    frame.loc[held, "evidence"] = RECORD_HELD_TEXT
    frame.loc[made & ~held, "evidence"] = RECORD_NOPAIR_TEXT
    frame.loc[made, "would_lift"] = RECORD_HELD_LIFT
