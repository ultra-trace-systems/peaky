"""`peaky universe build | verify | install | show | roles | diff`, `peaky run-key`, `peaky review ...` and
`peaky levels map`."""
from __future__ import annotations

import json
import sys


def add_parsers(sub) -> None:
    pU = sub.add_parser("universe", help="the local name universe (3c by name): build, verify, install, show, roles, "
                                         "diff -- offline; nothing of it is committed")
    pUs = pU.add_subparsers(dest="verb", required=True)
    b = pUs.add_parser("build", help="build a bundle from the local overlay's inputs (md5-checked)")
    b.add_argument("--overlay", required=True, help="the local overlay TOML (input paths + md5s)")
    b.add_argument("--out", required=True)
    b.add_argument("--version", required=True, help="YYYY.MM.N (provisional: YYYY.MM.pN)")
    b.add_argument("--universe-roles", default=None, help="a roles override TOML (default: data/universe/sources.toml)")
    b.add_argument("--provisional", action="store_true")
    v = pUs.add_parser("verify", help="check a bundle's sha256s against its lock.json")
    v.add_argument("bundle")
    i = pUs.add_parser("install", help="copy a verified bundle into $PEAKY_UNIVERSE_DIR / $XDG_DATA_HOME/peaky/universe")
    i.add_argument("bundle")
    s = pUs.add_parser("show", help="the universe's verdict for one neutral formula")
    s.add_argument("formula")
    s.add_argument("--universe", default=None)
    s.add_argument("--universe-roles", default=None)
    r = pUs.add_parser("roles", help="the merged roles (content and sha256)")
    r.add_argument("--universe-roles", default=None)
    d = pUs.add_parser("diff", help="formulas whose n, lift or name differ between two bundles (gains and losses "
                                    "apart)")
    d.add_argument("old")
    d.add_argument("new")
    d.add_argument("--universe-roles", default=None)
    pU.set_defaults(func=cmd_universe)
    k = sub.add_parser("run-key", help="a run directory's run_key and how it was derived")
    k.add_argument("run_dir")
    k.set_defaults(func=cmd_run_key)
    pR = sub.add_parser("review", help="row reviews after assignment (one store per run_key, outside the run dir)")
    pRs = pR.add_subparsers(dest="verb", required=True)
    for verb, hlp in (("add", "append a review (JSON file) to the run's store"),
                      ("show", "the run's reviewed rows: rule level, reviewed level, reported level"),
                      ("export", "review_log.csv + reviewed_summary.json to --out (never the run dir)"),
                      ("packet", "one JSON packet per row for an agent or a human reviewer")):
        q = pRs.add_parser(verb, help=hlp)
        q.add_argument("run_dir")
        q.add_argument("--review-store", dest="review_store", default=None,
                       help="the store dir (default $PEAKY_REVIEW_STORE or $XDG_DATA_HOME/peaky/reviews); every "
                            "export records the store path and the review file's sha256")
        q.add_argument("--evidence-kinds", dest="evidence_kinds", default=None, metavar="FILE",
                       help="an evidence-kinds override TOML merged over data/levels/evidence_kinds.toml (default: "
                            "$PEAKY_EVIDENCE_KINDS; this flag takes precedence)")
        if verb == "add":
            q.add_argument("--file", required=True)
            q.add_argument("--evidence", action="append", default=[], metavar="KIND:REF[:FIELD=VALUE...][:note=TEXT]",
                           help="one cited piece of evidence (repeatable), appended to the file's `evidence`: the "
                                "kind id, where the evidence is (ref), then the kind's other fields and an optional "
                                "note. A ref may hold ':' and '='; after the ref, a segment of the form name=value "
                                "is read as a field, so a ref with such a segment goes through --evidence-json")
            q.add_argument("--evidence-json", dest="evidence_json", default=None, metavar="FILE",
                           help="a JSON list of citations ({kind, ref, ..., note}) appended to the file's `evidence`")
        if verb in ("show", "export"):
            q.add_argument("--all-rows", dest="all_rows", action="store_true",
                           help="every row of the run's evidence levels, an unreviewed one at its rule level")
        if verb in ("export", "packet"):
            q.add_argument("--out", required=True)
        if verb == "packet":
            q.add_argument("--rows", required=True, help="CSV with line_mz, ion, neutral_formula, adduct")
    pR.set_defaults(func=cmd_review)
    pM = sub.add_parser("levels", help="the evidence scale: how each level is reached (automatic rules, reviews)")
    pMs = pM.add_subparsers(dest="verb", required=True)
    m = pMs.add_parser("map", help="the level map: every code, the automatic rule(s) that assign it and the evidence "
                                   "sets a review must cite to give it")
    m.add_argument("--format", choices=("md", "json"), default="md")
    m.add_argument("--evidence-kinds", dest="evidence_kinds", default=None, metavar="FILE",
                   help="an evidence-kinds override TOML (default: $PEAKY_EVIDENCE_KINDS; this flag takes precedence)")
    pM.set_defaults(func=cmd_levels)


def cmd_universe(args) -> None:
    from peaky.assignment.levels import universe as UV
    from peaky.lists.universe import build as B
    from peaky.lists.universe import schema as SCH
    roles = SCH.load(getattr(args, "universe_roles", None))
    try:
        if args.verb == "build":
            lock = B.build(args.out, version=args.version, overlay=args.overlay, roles=roles,
                           provisional=args.provisional)
            print(json.dumps(lock["size"]))
        elif args.verb == "verify":
            bad = B.verify(args.bundle)
            if not bad:
                B.check_bundle_roles(args.bundle)       # an intact bundle whose roles break the licence rule: refused
            print("intact" if not bad else f"DAMAGED: {bad}")
            if bad:
                sys.exit(1)
        elif args.verb == "install":
            print(B.install(args.bundle))
        elif args.verb == "show":
            uv, how = UV.resolve(args.universe, roles, formulas={args.formula})
            if uv is None:
                print(f"no universe ({how})")
                return
            h = uv.hit(args.formula)
            print(f"universe {uv.version} ({how}); complete={uv.complete}")
            print(json.dumps({k: v for k, v in h.__dict__.items()}, indent=1, default=str) if h else "labelled")
            print("rule_3c_why:", h.why() if h else "")
        elif args.verb == "roles":
            print(roles.toml, end="")
            print(f"# sha256 {roles.sha256}")
        elif args.verb == "diff":
            gains, losses, other = diff(args.old, args.new, roles)
            print(f"# gains (lift in {args.new}, not in {args.old}): {len(gains)}")
            for x in gains:
                print("GAIN", *x, sep="\t")
            print(f"# losses: {len(losses)}")
            for x in losses:
                print("LOSS", *x, sep="\t")
            print(f"# n or name changed, lift unchanged: {len(other)}")
            for x in other:
                print("CHANGE", *x, sep="\t")
    except (B.BuildError, SCH.RolesError, FileNotFoundError) as e:
        sys.exit(f"[universe] {e}")


def diff(old: str, new: str, roles) -> tuple[list, list, list]:
    import csv
    import gzip
    import os

    from peaky.assignment.levels import universe as UV

    def forms(p):
        with gzip.open(os.path.join(p, "members.csv.gz"), "rt") as fh:
            return {r["formula"] for r in csv.DictReader(fh)}
    fs = sorted(forms(old) | forms(new))
    a, b = UV.Universe.load(old, roles), UV.Universe.load(new, roles)
    gains, losses, other = [], [], []
    for f in fs:
        x, y = a.hit(f), b.hit(f)
        lx, ly = bool(x and x.evaluable and x.lift), bool(y and y.evaluable and y.lift)
        row = (f, x.n if x else "", y.n if y else "", x.name if x else "", y.name if y else "")
        if ly and not lx:
            gains.append(row)
        elif lx and not ly:
            losses.append(row)
        elif x and y and (x.n != y.n or x.name != y.name):
            other.append(row)
    return gains, losses, other


def cmd_run_key(args) -> None:
    from peaky.reporting import run_identity as RI
    try:
        key, how = RI.run_key_how(args.run_dir)
    except RI.NoIdentity as e:
        sys.exit(f"[run-key] {e}")
    print(f"{key}\t{how}")


_FIELD = "^[A-Za-z_][A-Za-z0-9_]*="


def parse_evidence(text: str) -> dict:
    """One ``--evidence KIND:REF[:FIELD=VALUE...][:note=TEXT]`` as a citation mapping. The segments after the kind
    that do not read ``name=`` belong to the ref (a run key or a URL may hold ':'); after the first ``name=`` segment,
    a segment that does not read ``name=`` continues the previous field's value (a note may hold ':')."""
    import re
    parts = str(text).split(":")
    kind = parts[0].strip()
    if not kind or len(parts) < 2:
        raise ValueError(f"--evidence {text!r}: expected KIND:REF[:FIELD=VALUE...][:note=TEXT]")
    ref, fields, last = [], {}, None
    for seg in parts[1:]:
        if re.match(_FIELD, seg):
            name, val = seg.split("=", 1)
            if name in fields or name in ("kind", "ref"):
                raise ValueError(f"--evidence {text!r}: field {name!r} given twice")
            fields[name], last = val, name
        elif last is None:
            ref.append(seg)
        else:
            fields[last] += ":" + seg
    out = {"kind": kind, "ref": ":".join(ref)}
    out.update(fields)
    return out


def review_record(args) -> dict:
    """The review of `peaky review add`: the --file JSON, its `evidence` extended by --evidence-json and --evidence."""
    with open(args.file) as fh:
        rec = json.load(fh)
    if not isinstance(rec, dict):
        raise ValueError(f"--file {args.file}: expected one review (a JSON object), got a JSON {type(rec).__name__}")
    extra = []
    if getattr(args, "evidence_json", None):
        got = json.load(open(args.evidence_json))
        if not isinstance(got, list):
            raise ValueError(f"--evidence-json {args.evidence_json}: expected a JSON list of citations")
        extra += got
    extra += [parse_evidence(t) for t in (getattr(args, "evidence", None) or [])]
    if extra:
        have = rec.get("evidence")
        if have is not None and not isinstance(have, list):
            raise ValueError(f"--file {args.file}: its evidence is a {type(have).__name__}, not a list: "
                             "--evidence / --evidence-json cannot be added to it")
        rec["evidence"] = list(have or []) + extra
    return rec


def cmd_review(args) -> None:
    import pandas as pd

    from peaky.assignment.levels import levelmap as LM
    from peaky.reporting import reviews as RV
    # the table is read only when a review needs it (reviews._Table); a broken override fails only those commands
    kinds = getattr(args, "evidence_kinds", None)
    try:
        if args.verb == "add":
            rec = RV.add(args.run_dir, review_record(args), store=args.review_store, kinds=kinds)
            print(f"[review] {rec['review_id']} -> {RV.store_file(rec['run_key'], args.review_store)}")
        elif args.verb == "show":
            print(RV.reported(args.run_dir, store=args.review_store, kinds=kinds,
                              all_rows=args.all_rows).to_string(index=False))
        elif args.verb == "export":
            print(json.dumps(RV.export(args.run_dir, args.out, store=args.review_store, kinds=kinds,
                                       all_rows=args.all_rows), indent=1))
        elif args.verb == "packet":
            rows = [RV.row_key(r) for r in pd.read_csv(args.rows, dtype=str, keep_default_na=False).to_dict("records")]
            for p in RV.packet(args.run_dir, rows, args.out, kinds=kinds):
                print(p)
    except (RV.ReviewError, LM.EvidenceKindsError, OSError, ValueError) as e:
        sys.exit(f"[review] {e}")


def cmd_levels(args) -> None:
    from peaky.assignment.levels import levelmap as LM
    try:
        kinds = LM.load(override=args.evidence_kinds)
    except (LM.EvidenceKindsError, OSError) as e:
        sys.exit(f"[levels] {e}")
    entries = LM.level_map(kinds)
    if args.format == "json":
        print(LM.render_json(entries, kinds), end="")
    else:
        print(LM.render_markdown(entries), end="")
        print(f"\nevidence kinds sha256 {kinds.sha256}" + (f" (override {kinds.override_path})"
                                                          if kinds.override_path else ""))
