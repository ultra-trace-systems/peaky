# Reference-list snapshots

How peaky reads external chemical lists (NORMAN-SLE suspect lists, PubChemLite,
curated compendia) so that a run made today gives the same names, and says
why, when it is re-executed years from now.

## The rule

**A run never touches the network.** It reads snapshot files from a catalog
directory, resolved through that directory's lockfile, verifies each one's
content hash, and records in its manifest exactly which snapshots it read.
Importers fetch; runs read.

```
source (Zenodo / API)  ->  importer  ->  snapshot (schema v2 JSON)  ->  catalog.lock  ->  run
   network, by hand         fails loudly     pinned by sha256          verified at load    manifest["lists"]
```

Why not an API call at run time: reproducibility (the database changes under
you), cost (thousands of lookups per file against rate-limited public APIs),
deployment (instrument PCs are offline or firewalled), longevity (URLs and API
shapes change). Live lookups belong to the agent layer and to `peaky lists
import`, both of which are explicit, recorded steps.

## Layout

| what | where |
|---|---|
| bundled catalog | `peaky/data/peaklists/*.json` + `catalog.lock` (ships in the wheel) |
| user catalog | `$PEAKY_LISTS_DIR`, default `~/.cache/peaky/lists`, with its own `catalog.lock` |
| schema + hash | `peaky/lists/snapshot.py` |
| lock | `peaky/lists/lock.py` |
| importers | `peaky/lists/importers/<source>.py`, registered in `IMPORTERS` |
| runtime loader | `peaky/assignment/reflists.py::load_catalog` (verifies, caches per process) |
| manifest record | `reflists.lists_record` -> `run_manifest.json["lists"]`, `batch_summary.json["lists"]`, `<sid>_manifest.json["lists"]` |

A user-directory list of an id the bundled catalog also has wins, with a
warning; the manifest records the file either way.

## Commands

```bash
peaky lists verify                     # every list, every directory; exit 1 on a mismatch
peaky lists show norman_sle_s22_epacons
peaky lists lock --dir peaky/data/peaklists   # after adding or editing a bundled list
peaky lists import norman_sle_s22_epacons          # -> the user directory
peaky lists import norman_sle_s22_epacons --bundle # -> the bundled catalog (redistributable licence only)
peaky batch --batch "Site A Ur 122-600 ..." --dataset "Site A campaign" --reagent Ur --lists norman_sle_s22_epacons
```

`--lists ID[,ID]` (or `$PEAKY_LISTS`) activates lists by id beside the ones
the batch / dataset names unlock by keyword. An unknown id stops the run
before any work; a list whose hash does not match its lock stops it too.

## Bundled snapshots

| id | source | what it names | why |
|---|---|---|---|
| `norman_sle_s22_epacons` | NORMAN-SLE S22, US EPA consumer-product suspects (Phillips et al. 2018), 1664 compounds | solvents, glycol ethers, fragrances, plasticizers, siloxanes, repellents, some pesticides | the consumer-product chemistry a urea / ammonium CIMS sees in a city |
| `norman_sle_s28_eubiocides` | NORMAN-SLE S28, EU biocidal active substances from the NORMAN priority list (Rüdel 2018), 160 substances | isothiazolinone preservatives (MIT, CMIT, BIT, OIT, DCOIT), antifoulants, wood and film preservatives, repellents, insecticides | the biocides a CIMS sees downwind of a built or marine environment; each species keeps its EU product types (`product_types.approved` with Annex V labels), authorised-product counts and phase-out status as display-only keys |

Both are `name`-role, `compound`-scope lists, not active unless asked for. The
two overlap on a handful of substances (malathion, MIT, BIT, DEET); a formula
named by both lists carries both names, each with its list id. Their roles in
the name universe are separate data (`peaky/data/universe/sources.toml`: the
S28 source lifts, the S22 source counts; below).

## What a list does, and does not do

A list is a **namer, never evidence**. What it does at assignment time is one
switch, `--list-roles`, and a new run started from the CLI runs it `off`:
the lists name, and never steer assignment.

### At the levels: names (every preset)

- An active list prints its named entries for a row's neutral in `context` and
  `named_list` (with the citation in `named_citation`), and each named hit
  carries a *list specificity* tag: how many formula neighbours (+-CH2, +-H2,
  +-O) of the neutral the same list also names. A list that names every
  neighbour names everything; the tag is the reader's warning.
- **3c comes from the name universe, not from the lists a run activates.** A
  row reads 3c when its neutral / adduct split is pinned and the installed
  universe holds exactly one compound for its neutral formula across all its
  integrated lists, named by a lifting source ([EVIDENCE_LEVELS.md](EVIDENCE_LEVELS.md)
  §7). The universe is built and installed locally (`peaky universe build |
  verify | install | show | roles | diff`; see
  [peaky/data/universe/README.md](../peaky/data/universe/README.md)); with none
  installed nothing reaches 3c by name, whatever lists the run activated (the level option
  `rule = legacy` alone keeps the pre-universe 3c, for reproduction). The
  levels themselves are computed from the spectra: the name adds the identity
  step only.
- The universe also integrates lists that are no catalog list. NORMAN SusDat
  (the merged NORMAN suspect list, `[source.susdat]`) is one: an active
  `count` source with `assign = never`. Its compounds count against a single
  name (a second compound it holds keeps the formula at 4a / 4b, its name
  among `universe_candidates`), it never supplies the name, and it never acts
  at assignment.
- A named hit of an active list whose universe source has role `lift` (or the
  registry's) anchors the levels' internal pass as `listed` (level option
  `inpass_listed=all` counts every active-list hit).

### At assignment: the list-roles switch

`--list-roles on|off|none|PARTS` (`peaky assign`, `peaky batch`, `peaky pool`;
`reflists.ListRoles`). The run records it as `list_roles`: the preset, the
parts, `honour_never`, `reproduce` and which active lists acted (`acting`: id,
source, acts) in a single sample's `<ID>_<UTC>_manifest.json`, and with the
universe roles in force (`universe_roles`) in a batch's
`batch_summary.json`. The parts:

| part | what it does when on |
|---|---|
| `prior` | pass-1 arbitration's near-tie bonus (`cfg.reflist_prior`) for a neutral on an acting list (on a TOF keyed to the ion) |
| `exempt` | the acting lists' formulas join the curated set (`directors.curated_formulas`), which spares a reading at the plausibility demotes, the degeneracy count, the element-evidence stage, pass 7's element gate (a curated P / I that the context budgets at 0 needs no third ion channel) and the batch's isotopologue gate and element-signature removal |
| `rescue` | pass 8, the reflist rescue: unexplained peaks matched by mass to acting-list formulas, re-scored by the server, committed when the isotope line confirms, else a tentative Candidate with the lead `reflist_dim` |
| `rearbitrate` | the off-calibration winner re-arbitration reads the acting lists' formulas |
| `registry_exempt` | the pass-0 registry's formulas join the curated set |
| `registry_commit` | pass 0 runs (the registry's known species committed and locked), and the batch locks them |

| preset | prior | exempt | rescue | rearbitrate | registry_exempt | registry_commit |
|---|---|---|---|---|---|---|
| `off` -- **the default of a new CLI run** ("names only") | 0 | 0 | 0 | 0 | 1 | 1 |
| `on` -- the lists' assignment roles as before the switch | 1 | 1 | 1 | 1 | 1 | 1 |
| `none` -- no pass 0, no list role | 0 | 0 | 0 | 0 | 0 | 0 |
| `prior=0,rescue=1,...` -- parts over `on` | | | | | | |

- **Who runs `off`.** `peaky assign`, `peaky batch` and `peaky pool` without
  the flag, and every run started through `peaky mcp` (`assign_sample`,
  `run_batch`). A library caller (`assign.run`, `pipeline.run_batch`) whose
  `cfg` carries no `list_roles` and whose process has no `$PEAKY_LIST_ROLES`
  reads `on`, as before. A replay runs as its record ran
  ([REPLAY.md](REPLAY.md)).
- **`assign = never`.** A list whose universe source has `assign = "never"` in
  `sources.toml` does not act at assignment under `on`, `off`, `none` or any
  parts (`honour_never` holds; parts cannot clear it); only the `legacy`
  preset ignores it (below). It still names at the levels. Every active catalog list must map to exactly one source through
  `inputs[].snapshot`; a list that maps to none, or to two, refuses the run. A
  user-imported list is declared in a `--universe-roles` file with `role =
  "none"` and `assign = "may"` (the universe README shows the block).
- **`legacy`** reproduces a run made before the switch, every list acting and
  `assign = never` ignored. It needs `--reproduce RUN` (a run dir whose
  `batch_summary.json` records no `list_roles` and whose run key resolves;
  its key is recorded), and `--reproduce` is refused without `--list-roles
  legacy`. Parts never clear `honour_never`.

The known-answer test (`tests/test_lists_known_answer.py`) shows the division.
It runs as a library caller (lists `on`): with peaky's hard-coded
organophosphate dictionaries removed, malathion (C10H19O6PS2) in a synthetic
uronium spectrum is certified by pass 7 from three ion channels converging on
one neutral mass (the CHON grid cannot reach a P/S2 formula), and the active
EPACONS snapshot names it in `context` (`reflist:norman_sle_s22_epacons =
Malathion`). With a universe that holds one compound for C10H19O6PS2, named by
a lifting source, the pinned `[M+H]+` and `[M+NH4]+` readings read 3c. The
same run without the list (and without a universe) finds it and leaves it
unnamed: no list in `context`, never 3c.

## Schema v2 and the lock

See `peaky/data/peaklists/README.md` for the schema block. The content hash is
over the canonical species payload (`formula, name, inchikey, inchikey_block,
cas, ids, radical`; sorted; compact JSON), so layout never matters and a
changed species always does. The lock pins `{version, sha256, file,
source_doi, roles, schema_version}` per id. Updating a list = re-import (new
snapshot + lock entry) in one commit; an old run's manifest still names the
hash it read.

## Writing an importer

One module per source under `peaky/lists/importers/`, registered in
`IMPORTERS`. It must: pin the record id, file name, byte size and the
publisher's md5 as constants; read the publisher's record and refuse a file
whose checksum differs (a new version is a deliberate constant change, not a
surprise); assert the exact header; derive `formula` with
`chemistry.parse_formula` / `format_formula` and exclude anything
`reflists._not_a_neutral` refuses (recorded under `provenance.excluded` with
the reason); compare the source's monoisotopic mass to peaky's; strip `, ppm`
from names (the batch's known-label parser ends a label there); build the
snapshot with `source`, `importer`, `references`, `provenance.attribution`
(the licence's attribution text) and `sha256`; validate; write; update the
lock. Only CC-BY / public-domain sources may be bundled.

## Reserved roles, not yet consumed

- `propose`: a pass-0 proposer family from data, to retire the dictionaries in
  `passes/directors.py::_known_species` (the gates -- >= 2 channels or a
  diagnostic isotope -- stay in code). Not needed for detection: pass 7 (and,
  under `--list-roles on`, pass 8) already finds a listed off-grid formula.
- `isomer_count`: known structures per formula (PubChemLite for Exposomics,
  CC-BY-4.0, Zenodo concept 10.5281/zenodo.5995885), to replace the hand-made
  `peaky/data/isomer_space.csv` with "plausible N of known M".
