"""Row reviews after assignment.

One append-only JSON-lines store per run, addressed by its run_key (reporting.run_identity), OUTSIDE every run dir:
``$PEAKY_REVIEW_STORE`` or ``$XDG_DATA_HOME/peaky/reviews/<run_key>.jsonl`` (':' written as '_'). A relevelled copy
shares the run_key and so reads the same file. No review code writes inside a run dir; exports go to ``--out``.

A review may lift or lower the reported level, with provenance and justification; ``rule_level`` (the row's
evidence_level) always stays visible. A review applies only while what it saw (rule level, universe version, roles
sha256, level options) still matches the row; otherwise it is shown as stale and never applied. Every export
records the store path and the sha256 of the review file it read (one store).

A review may name any code of the scale (scale.LEVEL_ORDER). A code no automatic rule assigns (1, 2a, 2b, 3a, 3d)
needs ``evidence``: citations whose kinds cover one of the code's evidence sets (peaky.assignment.levels.levelmap,
data/levels/evidence_kinds.toml and an optional override); every review stores the sha256 of the evidence-kinds
table it was validated against, and one that the table read later no longer admits is stale and never applied.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

import pandas as pd

__version__ = "1.2.0"  # 1.2.0: the evidence-kinds table read lazily (only for a review that needs it; export writes its
# sha or null with evidence_kinds_error); reviewed_level a string; the stamp fields set by add only; free-form evidence
# kept for the emitted codes (only mappings with a kind checked); duplicate citations stored once; only an admissible
# record supersedes; stale reasons "evidence kinds changed" vs "inadmissible record: ..."; all_rows in the run's row
# order; packet() carries the review route's requirements (review_route)
# 1.1.0: the full ladder (scale.LEVEL_ORDER) with structured evidence (levels.levelmap): a code no
# automatic rule assigns needs cited evidence covering one of its sets; evidence_kinds_sha256 stored; reported() adds
# level_source, review_evidence, reviewer_kind, reviewer_id (all_rows=True: every row of the run); a review the
# current evidence sets no longer admit is stale ("evidence kinds changed")
# 1.0.4: seen level_options compared without the retired options (_seen_value)
# 1.0.3: the newest review whose seen still matches applies (a newer stale one hides none)
# 1.0.2: ties go to the last appended; a missing time is filled; an unparseable record never supersedes

DECISIONS = ("confirm", "lift", "lower", "reject_5b", "defer")
REQUIRED = ("run_key", "line_mz", "ion", "neutral_formula", "adduct", "reviewer_kind", "reviewer_id", "decision",
            "reviewed_level", "justification")
SEEN_KEYS = ("rule_level", "universe_version", "roles_sha256", "level_options")


class ReviewError(ValueError):
    pass


def store_dir(override: str | None = None) -> str:
    if override:
        return os.path.expanduser(override)
    d = os.environ.get("PEAKY_REVIEW_STORE")
    if d:
        return os.path.expanduser(d)
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(xdg, "peaky", "reviews")


def store_file(run_key: str, override: str | None = None) -> str:
    return os.path.join(store_dir(override), run_key.replace(":", "_") + ".jsonl")


def row_key(r) -> tuple:
    return (f"{float(r['line_mz']):.5f}" if str(r.get("line_mz", "")) not in ("", "nan") else "",
            str(r.get("ion", "")), str(r.get("neutral_formula", "")), str(r.get("adduct", "")))


#: the fields add() stamps; a value given in a review for either is dropped
STAMP_KEYS = ("evidence_kinds_sha256", "evidence_kinds_override")


class _Table:
    """The evidence-kinds table, read once and only when a review needs it. ``src``: an EvidenceKinds, an override
    path (a CLI flag), None (the shipped table with $PEAKY_EVIDENCE_KINDS over it) or another _Table."""

    def __init__(self, src=None):
        self.src, self._t, self._err = src, None, None

    def get(self):
        from peaky.assignment.levels import levelmap as LM
        if isinstance(self.src, _Table):
            return self.src.get()
        if isinstance(self.src, LM.EvidenceKinds):
            return self.src
        if self._t is None and self._err is None:
            try:
                self._t = LM.load(override=self.src)
            except LM.EvidenceKindsError as e:
                self._err = str(e)
        if self._err is not None:
            raise ReviewError(self._err)
        return self._t


def _table(kinds) -> _Table:
    return kinds if isinstance(kinds, _Table) else _Table(kinds)


def needs_table(rec: dict) -> bool:
    """Whether judging ``rec`` reads the evidence-kinds table: a code no automatic rule assigns, or structured
    citations (mappings with a `kind`) in its evidence. A review of an emitted code with free-form evidence or none
    is judged without it, exactly as before the table existed."""
    from peaky.assignment.levels import levelmap as LM
    from peaky.assignment.levels import scale as SC
    return str(rec.get("reviewed_level")) not in SC.LEVELS or bool(LM.structured(rec.get("evidence")))


def validate(rec: dict, *, kinds=None) -> None:
    miss = [k for k in REQUIRED if rec.get(k) in (None, "")]
    if miss:
        raise ReviewError(f"review lacks {miss}")
    if rec["decision"] not in DECISIONS:
        raise ReviewError(f"decision {rec['decision']!r} is not one of {DECISIONS}")
    if rec.get("reviewer_kind") not in ("agent", "human"):
        raise ReviewError("reviewer_kind must be agent or human")
    from peaky.assignment.levels import scale as SC
    if not isinstance(rec["reviewed_level"], str):
        raise ReviewError(f"reviewed_level {rec['reviewed_level']!r} must be a string code, one of {SC.LEVEL_ORDER}")
    if rec["reviewed_level"] not in SC.LEVEL_ORDER:
        raise ReviewError(f"reviewed_level {rec['reviewed_level']!r} is not one of {SC.LEVEL_ORDER}")
    # the evidence: required (covering one of the code's sets) for a code no automatic rule assigns; for the others
    # only structured citations are checked (free-form evidence passes, as it always did). The table is read only
    # when it is needed
    if needs_table(rec):
        bad = _table(kinds).get().review_problems(rec["reviewed_level"], rec.get("evidence"))
        if bad:
            raise ReviewError("; ".join(bad))
    seen = rec.get("seen")
    if seen is not None and not isinstance(seen, dict):
        raise ReviewError("seen must be a mapping of " + ", ".join(SEEN_KEYS))
    if rec.get("timestamp_utc") is not None and utc(rec["timestamp_utc"]) is None:
        raise ReviewError(f"timestamp_utc {rec['timestamp_utc']!r} is not an ISO 8601 time")


def utc(ts) -> datetime | None:
    """An ISO 8601 time as an aware UTC datetime (a time without an offset is read as UTC); None when it does not
    parse. Reviews are ordered by it, never by the text."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        t = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        return (t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t).astimezone(timezone.utc)
    except (ValueError, OverflowError):     # OverflowError: boundary dates such as year 1 with a positive offset
        return None


def add(run_dir: str, rec: dict, *, store: str | None = None, kinds=None) -> dict:
    """Append one review (validated, keyed to the run's run_key and an existing row of its evidence levels) under
    an exclusive lock. ``kinds``: the evidence-kinds table, an override path, or None (the shipped table,
    $PEAKY_EVIDENCE_KINDS over it); read only when the review needs it (`needs_table`), and then its sha256 is stamped
    in the review, with the override's path as given when one was used. A value given for a stamp field is dropped;
    an exact duplicate citation is stored once. Returns the stored record."""
    from peaky.reporting import run_identity as RID
    key = RID.run_key(run_dir)
    rec = dict(rec)
    rec.setdefault("run_key", key)
    if rec["run_key"] != key:
        raise ReviewError(f"review is keyed to run {rec['run_key']}, this run is {key}")
    for k in STAMP_KEYS:
        rec.pop(k, None)
    if isinstance(rec.get("evidence"), list):
        rec["evidence"] = _dedupe(rec["evidence"])
    table = _table(kinds)
    validate(rec, kinds=table)
    if needs_table(rec):
        t = table.get()
        rec["evidence_kinds_sha256"] = t.sha256
        if t.override_path:
            rec["evidence_kinds_override"] = t.override_path
    path = store_file(key, store)
    if _inside(path, run_dir):
        raise ReviewError(f"the review store {os.path.dirname(path)} lies inside the run dir (runs are immutable)")
    rows = _rows(run_dir)
    if row_key(rec) not in rows:
        raise ReviewError(f"no row {row_key(rec)} in the run's evidence levels")
    # what the reviewer saw: every SEEN_KEYS entry, the ones not given filled from the run as it stands now, so a
    # later move of the rule level, the universe, the roles or the options always makes the review stale
    rec["seen"] = {**_seen_of(run_dir, rows[row_key(rec)]), **(rec.get("seen") or {})}
    rec.setdefault("review_id", str(uuid.uuid4()))
    rec.setdefault("supersedes", None)
    if rec.get("timestamp_utc") is None:    # absent or None: stamped now, so every stored record can be ordered
        rec["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    rec.setdefault("status", "accepted")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return rec


def _dedupe(evidence: list) -> list:
    """The evidence list with an exact repeat of a structured citation dropped (the first kept, the order kept);
    free-form items are kept as given."""
    seen, out = set(), []
    for c in evidence:
        if isinstance(c, dict) and "kind" in c:
            key = json.dumps(c, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
        out.append(c)
    return out


def _inside(path: str, d: str) -> bool:
    p, d = os.path.realpath(path), os.path.realpath(d)
    return os.path.commonpath([p, d]) == d


def load(run_key: str, *, store: str | None = None) -> list[dict]:
    path = store_file(run_key, store)
    if not os.path.isfile(path):
        return []
    with open(path) as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        try:
            return [json.loads(ln) for ln in fh if ln.strip()]
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _rows(run_dir: str) -> dict:
    """{row key: level row} of the run's evidence levels (tables/evidence_levels.csv), keyed as reviews are."""
    p = os.path.join(run_dir, "tables", "evidence_levels.csv")
    lv = pd.read_csv(p, dtype=str, keep_default_na=False)
    lv = lv.rename(columns={"mz": "line_mz"}) if "line_mz" not in lv.columns else lv
    return {row_key(r): r for r in lv.to_dict("records")}


def _seen_value(key: str, v):
    """A ``seen`` value as compared: level_options without the retired options (levels.naming.RETIRED_OPTIONS: no
    rule read them, and a run or relevel of this release no longer records them), so a review stays live across
    that change."""
    if key == "level_options" and isinstance(v, dict):
        from peaky.assignment.levels import naming as NM
        return {k: x for k, x in v.items() if k not in NM.RETIRED_OPTIONS}
    return v


def _seen_of(run_dir: str, row: dict) -> dict:
    with open(os.path.join(run_dir, "batch_summary.json")) as fh:
        summ = json.load(fh)
    uv = summ.get("universe") or {}
    # the roles the levels were made with: the universe record's, else (no universe) the ones the run assigned with
    roles = uv.get("roles_sha256") or ((summ.get("list_roles") or {}).get("universe_roles") or {}).get("roles_sha256")
    return {"rule_level": row.get("evidence_level", ""), "universe_version": uv.get("version"),
            "roles_sha256": roles, "level_options": summ.get("level_options")}


def evidence_text(evidence) -> str:
    """The cited evidence of a review as one cell: each structured citation `kind[ref]`, in a fixed order (kind, then
    ref), joined by ' + '; free-form evidence (any other item, or a value that is no list) as `free-form (<n> items)`
    after them ('' for none)."""
    from peaky.assignment.levels import levelmap as LM
    if evidence is None or evidence == [] or evidence == "":
        return ""
    cited = LM.structured(evidence)
    n_free = (len(evidence) - len(cited)) if isinstance(evidence, list) else 1
    cs = sorted((str(c.get("kind", "")), str(c.get("ref", ""))) for c in cited)
    parts = [f"{k}[{r}]" for k, r in cs]
    if n_free:
        parts.append(f"free-form ({n_free} item{'s' if n_free != 1 else ''})")
    return " + ".join(parts)


def _who(r) -> str:
    v = r.get("reviewer_id", "")
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True)


KINDS_CHANGED = "stale (evidence kinds changed)"
INADMISSIBLE = "inadmissible record"


def judge(rv: dict, kinds=None) -> str:
    """'' when a stored record is admissible -- its level a string code of the scale and, for a code no automatic
    rule assigns, its evidence admitted by the evidence-kinds table read now -- else why not: `stale (evidence kinds
    changed)` when the record was stamped with another table's sha256 and the current sets no longer admit it,
    `inadmissible record: <reason>` for a record that was never admissible. A record of an emitted code is never
    re-read against the table (its evidence is optional and may be free-form)."""
    from peaky.assignment.levels import scale as SC
    lvl = rv.get("reviewed_level")
    if lvl is None or lvl == "":
        return f"{INADMISSIBLE}: no reviewed_level"
    if not isinstance(lvl, str) or lvl not in SC.LEVEL_ORDER:
        return f"{INADMISSIBLE}: reviewed_level {lvl!r} is not a string code of the scale"
    if lvl in SC.LEVELS:
        return ""
    t = _table(kinds).get()
    bad = t.review_problems(lvl, rv.get("evidence"))
    if not bad:
        return ""
    stamped = rv.get("evidence_kinds_sha256")
    if isinstance(stamped, str) and stamped and stamped != t.sha256:
        return KINDS_CHANGED
    return f"{INADMISSIBLE}: " + "; ".join(bad)


COLUMNS = ["line_mz", "ion", "neutral_formula", "adduct", "rule_level", "reviewed_level", "reported_level",
           "review", "review_why", "stale", "review_id", "level_source", "review_evidence", "reviewer_kind",
           "reviewer_id"]


def reported(run_dir: str, *, store: str | None = None, kinds=None, all_rows: bool = False) -> pd.DataFrame:
    """One row per reviewed row of the run: rule_level, reviewed_level, reported_level, review (kind · who · when ·
    decision), review_why, stale, review_id, level_source ('review' where a review applies, else 'rule'),
    review_evidence (`evidence_text`), reviewer_kind, reviewer_id. Applies the newest non-superseded accepted
    admissible review (`judge`) whose ``seen`` matches; only an accepted, admissible record whose time parses
    withdraws the one it supersedes. ``kinds``: the evidence-kinds table, an override path or None (the shipped one
    with $PEAKY_EVIDENCE_KINDS over it), read only when a record needs it. ``all_rows``: every row of the run's
    evidence levels in the run's own order, an unreviewed one with its rule level (level_source 'rule')."""
    from peaky.reporting import run_identity as RID
    key = RID.run_key(run_dir)
    revs = load(key, store=store)
    table = _table(kinds)
    verdict: dict = {}

    def _judge(i, rv) -> str:
        if i not in verdict:
            verdict[i] = judge(rv, table)
        return verdict[i]
    rows = _rows(run_dir)
    # only an accepted, admissible review whose time parses withdraws the one it supersedes (a proposed draft never
    # does, and a record that can never be applied never withdraws a good one)
    superseded = {r.get("supersedes") for i, r in enumerate(revs)
                  if r.get("supersedes") and r.get("status") == "accepted" and utc(r.get("timestamp_utc")) is not None
                  and not _judge(i, r)}
    res = {}
    by = {}
    for i, r in enumerate(revs):
        if r.get("review_id") in superseded or r.get("status") != "accepted":
            continue
        t = utc(r.get("timestamp_utc"))
        if t is None:
            continue                # a record whose time does not parse cannot be ordered: never applied
        by.setdefault(row_key(r), []).append(((t, i), r))
    for k, rs in by.items():
        row = rows.get(k)
        if row is None:
            continue
        now = _seen_of(run_dir, row)

        def _seen_stale(rv):
            # a key the record lacks (a record written before add() filled them) is stale, never a free pass
            seen = rv.get("seen") or {}
            return any(k2 not in seen or _seen_value(k2, seen.get(k2)) != _seen_value(k2, now.get(k2))
                       for k2 in SEEN_KEYS)
        # the newest (in UTC; on equal times the last appended) admissible review whose `seen` still matches; with
        # none, the newest shows as stale -- a newer stale review never hides an older one that matches
        live = [x for x in rs if not _judge(x[0][1], x[1]) and not _seen_stale(x[1])]
        (_t, i), r = max(live or rs, key=lambda x: x[0])
        stale = not live
        rule = row.get("evidence_level", "")
        why = (r.get("justification", "") if not stale else _judge(i, r) or f"stale (rule level now {rule})")
        res[k] = {"line_mz": k[0], "ion": k[1], "neutral_formula": k[2], "adduct": k[3], "rule_level": rule,
                  "reviewed_level": "" if stale else r["reviewed_level"],
                  "reported_level": rule if stale else r["reviewed_level"],
                  "review": f"{r.get('reviewer_kind', '')} · {_who(r)} · {r.get('timestamp_utc', '')} · "
                            f"{r.get('decision', '')}",
                  "review_why": why, "stale": stale, "review_id": r.get("review_id", ""),
                  "level_source": "rule" if stale else "review",
                  "review_evidence": evidence_text(r.get("evidence")),
                  "reviewer_kind": r.get("reviewer_kind", ""), "reviewer_id": _who(r)}
    if not all_rows:
        return pd.DataFrame(list(res.values()), columns=COLUMNS)
    out = []
    for k, row in rows.items():             # the run's own row order, a reviewed row in its place
        if k in res:
            out.append(res[k])
            continue
        rule = row.get("evidence_level", "")
        out.append({"line_mz": k[0], "ion": k[1], "neutral_formula": k[2], "adduct": k[3],
                    "rule_level": rule, "reviewed_level": "", "reported_level": rule, "review": "",
                    "review_why": "", "stale": False, "review_id": "", "level_source": "rule",
                    "review_evidence": "", "reviewer_kind": "", "reviewer_id": ""})
    return pd.DataFrame(out, columns=COLUMNS)


def export(run_dir: str, out_dir: str, *, store: str | None = None, kinds=None, all_rows: bool = False) -> dict:
    """review_log.csv and reviewed_summary.json written to ``out_dir`` (never the run dir), with the store path and
    the sha256 of the review file read. ``kinds`` / ``all_rows`` as in `reported`. The summary records the
    evidence-kinds table's sha256, or null and `evidence_kinds_error` when the table cannot be read; the export fails
    only when a review it must judge needs the table."""
    from peaky.reporting import run_identity as RID
    if _inside(out_dir, run_dir):           # realpath, as add(): a symlink into the run dir is inside it
        raise ReviewError("an export never writes inside the run dir")
    key = RID.run_key(run_dir)
    path = store_file(key, store)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.isfile(path) else None
    table = _table(kinds)
    rep = reported(run_dir, store=store, kinds=table, all_rows=all_rows)
    try:
        ksha, kerr = table.get().sha256, None
    except ReviewError as e:
        ksha, kerr = None, (str(e) if len(str(e)) <= 300 else str(e)[:297] + "...")
    os.makedirs(out_dir, exist_ok=True)
    rep.to_csv(os.path.join(out_dir, "review_log.csv"), index=False)
    summ = {"run_key": key, "store": os.path.abspath(path), "store_sha256": sha, "n_reviews": len(load(key, store=store)),
            "n_applied": int((rep["level_source"] == "review").sum()) if len(rep) else 0,
            "rule_levels": rep["rule_level"].value_counts().to_dict() if len(rep) else {},
            "reported_levels": rep["reported_level"].value_counts().to_dict() if len(rep) else {},
            "evidence_kinds_sha256": ksha}
    if kerr is not None:
        summ["evidence_kinds_error"] = kerr
    with open(os.path.join(out_dir, "reviewed_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1, sort_keys=True)
    return summ


def packet(run_dir: str, rows: list[tuple], out_dir: str, *, kinds=None) -> list[str]:
    """One JSON packet per row key (the row's level record with its universe and HC0 columns, the run key, what a
    review must say it saw, and the review route's requirements: the evidence sets of each code no automatic rule
    assigns, the evidence kinds with label / shows / needs, the table's sha256 and override). It has no handle that
    can edit anything."""
    from peaky.reporting import run_identity as RID
    key = RID.run_key(run_dir)
    lv = _rows(run_dir)
    route = _table(kinds).get().requirements()
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for k in rows:
        row = lv.get(k)
        if row is None:
            raise ReviewError(f"no row {k}")
        pk = {"run_key": key, "row": row, "seen": _seen_of(run_dir, row),
              "answer_schema": "peaky/data/universe/review.schema.json", "review_route": route}
        body = json.dumps(pk, sort_keys=True, indent=1)
        name = hashlib.sha256(body.encode()).hexdigest()[:16] + ".json"
        with open(os.path.join(out_dir, name), "w") as fh:
            fh.write(body)
        out.append(os.path.join(out_dir, name))
    return out
