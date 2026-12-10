# The name universe: roles in the repo, data only on your machine

`sources.toml` (this directory) is the only universe file peaky ships. It holds, per source: its role
(`lift` / `count` / `record` / `none` / `names`), `r2_extra`, `assign`, an optional entry `scope`, the public identifiers of its
inputs, and the licence fields of the terms check. It holds no list content: no names, counts, memberships or
per-formula flags, no local path and no input digest.

The universe itself is built and installed locally:

    peaky universe build --overlay ~/.config/peaky/universe-overlay.toml --out DIR --version 2026.11.1
    peaky universe verify DIR
    peaky universe install DIR          # -> $PEAKY_UNIVERSE_DIR/<version>/ or $XDG_DATA_HOME/peaky/universe/<version>/

A build writes a `.gitignore` of `*` into its bundle dir, so git ignores what it writes; a dir that already holds a
`.gitignore` keeps its own, never rewritten. When that kept file does not ignore the list-derived files
(`build.LIST_DERIVED_FILES`: `members.csv.gz`, `compounds.csv.gz`, `coverage.csv.gz`; its patterns read in order as
git reads them for a file in that dir), the build prints a warning on stderr naming the files to add. A run uses `--universe V|PATH|none`, else the newest installed build; with none installed
the 3c-by-name rule is not evaluated (rows keep 4a / 4b and list every candidate). A run never fetches a universe. The rule itself is
`docs/EVIDENCE_LEVELS.md` §7; what the lists do at assignment (`--list-roles`) is `docs/LISTS.md`.

## The local overlay (never committed)

```toml
[inputs.dsstox]              # DSSTox dump zip (names and structure keys; contributes no members)
path = "/path/to/DSSTox_CCD_dump_CSVs.zip"
md5  = "..."
[inputs.comptox_membership]  # CSV list,dtxsid: every CompTox list named by a `comptox_list` input
path = "..."
md5  = "..."
[inputs.cpdat]               # CSV with a dtxsid column
[inputs.mcm_species]         # MCM species TSV
[inputs.S98_TIRECHEM]        # NORMAN S98 CSV
[inputs.mascope_entries]     # CSV source,formula,name,role,radical,... of Mascope shipped lists (ports)
[inputs.susdat_dtxsid]       # NORMAN SusDat DTXSID list, one DTXSID per line (an active count source:
                             # a build without it is incomplete for the committed roles)
[inputs.synonyms]            # optional CSV of normalised name pairs a,b (the keyless-name canon)
[filters.d8]                 # entry filter of the mascope_d8 source
formula = ["..."]
[coverage]                   # optional: a partial-coverage source's queried formulas (one per line), e.g. a
# s_x = "/path/to/query_set.csv"   provisional build that queried a list only for some formulas
```

Every input's md5 is checked before it is read; a mismatch refuses the build.

## Roles at run time

`--universe-roles FILE` merges `[source.<id>]` / `[rule]` keys over `sources.toml` (no rebuild). A file that sets
`[meta] merge = false` is a complete roles set instead: it is used as written, not merged over `sources.toml`, and
the `[rule]` keys it leaves out take their defaults (`schema.RULE_DEFAULTS`). `[rule] r2_one_extra` is read by no
code: R2 counts at most one further compound per formula, whatever the key says (none when every R2
source holding the formula holds the one counted compound). A `names` source (DSSTox) supplies names and structure keys and no
members, so it is never counted and never required. Completeness is
recomputed at load from the roles in force and the build's `sources.json`: a required source (active, role lift or
count, or `r2_extra`) that the build does not hold, or a member of a source the roles do not know, means the rule is
not evaluated for any row. A user-imported catalog list is declared with an assign-only role, which never affects
completeness:

```toml
[source.my_list]
role   = "none"
assign = "may"
inputs = [{ snapshot = "my_list" }]
```

NORMAN SusDat (`[source.susdat]`) counts as a name source: status `active`, role `count`,
`r2_extra = false`, `assign = "never"`, `redistribute = "omit"`. Each SusDat compound counts toward a formula's n like
any counting source's, so a formula for which SusDat holds a second compound beside a lifting source's single one no
longer lifts (the row keeps its 4a / 4b and SusDat's compounds join `universe_candidates`), and a compound only SusDat
holds is counted but never supplies the name. It never acts at assignment (`assign = never`; no catalog snapshot
maps to it, so no `--list-roles` preset reaches it). Being active and counting, it is required: a build without the
`susdat_dtxsid` input reads `universe <version> lacks susdat` and evaluates no row under the committed roles. A build
that held the input while the source was reserved serves the new role at load, with no rebuild (roles are applied at
load). `--universe-roles` with `[source.susdat] status = "reserved"` gives the earlier counting back (a different
roles sha256, recorded in the run). That holds for new runs: `peaky relevel` reapplies the roles an existing run
recorded, so relevelling a run made under the reserved status needs `--universe-roles` with the committed
`sources.toml` to count SusDat, and every accepted review on a run relevelled that way goes stale (its `seen`
record names the old roles sha256) until it is recorded again.

## Names on local outputs

A lifting member's showable name is its DSSTox preferred name, else peaky's own registry label. A source's own text
is shown only with `[rule] show_source_names = true` (a local choice for local ledgers) or once that source's
`redistribute = "names"` has passed the terms check.

## The terms check

Every source starts with `licence = ""`, `licence_evidence = ""` and `redistribute = "omit"`. A source may leave
`omit` only when both licence fields are filled from the source's own page, DOI or file and signed off. NORMAN
SusDat's are filled (`CC-BY-4.0`, from the licence of its Zenodo record, whose DOI and version the fields and its
`citation` name); it stays `omit`, since filled fields alone are no sign-off. Roles in
which a source's `redistribute` is not `omit` while either field is empty are refused (`schema.check_redistribution`;
the test suite pins every call) wherever they reach a universe: `peaky universe build` and `peaky universe install`
before they write anything, `peaky universe verify`, a bundle given as `--universe PATH` (the roles it recorded),
`--universe-roles` at `peaky assign`, `batch`, `pool` and `relevel` before the run starts, and every load of a
universe. `redistribute` governs only a future public artefact; this branch builds none.
