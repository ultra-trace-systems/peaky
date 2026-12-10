"""The evidence scale end to end on two real Orbitrap batches (the level fixtures).

tests/fixtures/levels/v1_nitrate/ (a labelled-nitrate batch, 12 files) and
v1_uronium/ (a uronium batch, 10 files) are batch run directories cut to what
the scale's pooled stage reads: every per-file ledger row (the isotope probes
need every peak, not only the committed ones) in the columns the stage reads,
the merged ledger's reading columns, the time-series rows the stage reads (the
M0 groups route co-variation joins, the m/z bins the amine gate looks up), the
batch checks' tables and the batch summary's width model, reagent, context,
reference lists and their activation record, per-file gates. Sample ids
(s01..) and peak ids (p00001..) are stand-ins in the originals' order.

When they were cut, every set levelled from the fixture equalled the level of
its full run directory (no partners) on every output and fact column, so the
fixtures carry every input the stage reads. `expected_levels_v1.csv.gz` is the
level table the core gave then, and the golden vectors are its counts. Both
are pinned until the user signs off the vectors. A change that moves them is a
change of the scale and must say so.

Regenerate from the fixtures in the repo (no run directories needed), with the
environment the tests level under (tests/conftest.py): no installed name
universe, no universe, roles or level-option override and no list-roles
switch, e.g.
`env -u PEAKY_LIST_ROLES -u PEAKY_UNIVERSE -u PEAKY_UNIVERSE_ROLES
-u PEAKY_LEVEL_OPTIONS PEAKY_UNIVERSE_DIR=tests/data/no-universe-installed
build_fixtures.py --expected-only` (the cutter, kept outside the repository
because it reads the real run directories). Every one of them matters:
PEAKY_UNIVERSE=<path> loads that bundle and bypasses PEAKY_UNIVERSE_DIR,
PEAKY_UNIVERSE_ROLES and PEAKY_LEVEL_OPTIONS change what the rule reads,
PEAKY_LIST_ROLES what the lists do. Without them the table depends on the
machine's shell and installed universe, and the tests reject it.

`scripts/level_ledger.py` re-levels the same run directory with its own
decision layer and must agree row for row (skipped, with the reason, only if
the script cannot run or lacks the scale's decision layer, its `--mode` option).
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from peaky.assignment import evidence as EV
from peaky.assignment.levels import scale as SC

FIX = Path(__file__).resolve().parent / "fixtures" / "levels"
REPO = Path(__file__).resolve().parents[1]
SETS = ("v1_nitrate", "v1_uronium")
EXPECTED = FIX / "expected_levels_v1.csv.gz"
VECTOR_ORDER = "/".join([*SC.LEVELS, *SC.BUCKETS])
#: the golden vectors (pairs, 2c/3b/3c/4a/4b/4c/5a/5b/reagent/NA; 2c emitted since 0.11.0, 3b with the MS2 step -- only with MS2
#: facts, none here -- none in these fixtures; 4c since the level gradient)
GOLDEN = {
    # the lowconf ceiling (0.10.0 release fixes) moves 28 (nitrate) / 15 (uronium) pairs 5b -> 5a, and one nitrate 3c
    # (a reflist_dim lead certified by the list that rescued it) reads 4b; before: 10/186/289/472/892/1/0 and
    # 17/75/913/125/31/0/0 (before the release fixes). The fluorine ceiling (user's ruling, 2026-10-28) moves 388
    # nitrate pairs 5b -> 5a: before it 9/186/290/500/864/1/0; signed off by the user 2026-10-28. The level space
    # without cross-family mixtures (D4) moves 9 CHO nitrate pairs 5a -> 4b, each left only an F+Cl formula (no
    # chlorine family open); a Br and a Cl reading left only such a formula stay 5a (no own 81Br / 37Cl line).
    # The label guard's plausibility half re-cut the split text of 66 nitrate pairs (all at 5a / 5b); it was dropped
    # after a check on reference identifications, so the expected table is the one before it again (G2 alone moves none here)
    # Level 3 building on 4a on every instrument moves the 3c pairs without a positive
    # fact to 4b: 6 nitrate and 10 uronium pairs (before: 9/186/299/879/476/1/0 and 17/75/913/140/16/0/0)
    # The level gradient step 1 (a relabel) splits the old 4b by the pinned split: 305 =
    # 189 pinned without a fact (4b) + 116 open or ion-only (4c: 54 split open, 62 [M]-.); no other level moves
    # Test (b)'s committed-reading rule (checked on reference identifications) moves 1 nitrate pair
    # 5a -> 4c (C6H7BrO3 [M-H]-: its one competitor excluded, split open) and excludes 2 more competitors of a 5b pair
    # (before: 0/0/3/186/189/116/879/476/1/0)
    # The name universe (3c = a pinned split + exactly one named compound in the installed universe)
    # with NO universe installed -- the test session's state (tests/conftest.py): nothing reaches 3c
    # by name, so the 3 nitrate 3c pairs (C15H24O / C3HF5O2 [M-H]-, C2HF3O2 [M+^NO3]-) read 4a; the in-pass
    # "listed" token counts only lift-role lists (inpass_level / inpass_why move on 154 / 27 rows of both sets, no
    # level); before: 0/0/3/186/189/117/878/476/1/0
    # Competitors 0.7.2 (a competitor's ppm from its best-scoring alternative when tied or in window, else from the
    # file whose id sorts first; never from the files' order) re-orders the competitor text, keyed on that ppm:
    # competitors_left on 75 rows and the 'competitors left:' head of would_lift on 23 (the expected table is re-cut
    # on those two columns only; same competitors, another order); no level, claim or vector moves
    # Competitors 0.7.4 (the engine alternatives read in one fixed order: an alias ion takes the name of the reading
    # that sorts first) renames one competitor on 6 rows (a nitrate cluster X [M+NO3]- and its covalent reading
    # X+HNO3 [M-H]-, one ion: 5 rows to the covalent name, 1 to the cluster name; the same place in competitors_left);
    # on 2 5b rows (C14H2F17NO, C7H4F13N3O6 [M+NO3]-) the renamed reading is no longer excluded
    # by the isotope tests (they read a reading's adduct as well as its ion), so one more competitor is left
    # (competitors_left, n_excl_iso -1, evidence's 'isotopes exclude / left' counts); no level, claim or vector moves
    # Competitors 0.7.6 (the alias rule: a competitor ion is excluded only when every reading it was met as is; the
    # label twin reads the adduct and is run on each reading) keeps 26 competitors on 25 rows (21 at 5a, 4 at 5b) that
    # the twin excluded under their cluster name while their covalent reading stands: competitors_left (one more name;
    # C31H2F14 [M-H]- two), n_excl_iso (-1; -2), evidence's counts, and on the 21 5a rows inpass_why ('competitors
    # left (N)') and would_lift; 117 cells, no level, claim or vector moves
    "v1_nitrate": (1850, "0/0/0/189/189/117/878/476/1/0"),
    # Q4 (the 13C line is a 4a fact only at predicted S/N >= 10 inside the run's own 13C band)
    # moves 2 uronium pairs 4a -> 4b (before: 7/75/923/140/16/0/0); 4 nitrate pairs gain the 13C fact and
    # 2 lose it with no level change
    # The 0.11.0 follow-up fixes move no level here (both sets have their own 13C band; their registry names that reach 3c
    # are also cited by a snapshot): it re-words the Orbitrap 4b would-lift (every 4a fact), writes ceilings on 5a
    # only (145 nitrate / uronium 5b rows lose theirs, kept as 'ceiling under 5b:' tag kinds), tags a pending
    # registry citation and writes the list-rescue withholding's 3c on 3 split-open uronium rows
    # The registry citations (data file filled) drop the 'citation pending' tag on 4 rows
    # (3 nitrate, 1 uronium); no level moves
    # The level gradient step 1 splits the old 925 4b: 298 pinned without a fact (4b) + 627 split open (4c)
    # The level gradient step 2a (rule C's batch 13C reading, strict tolerance, as a 4a fact) moves C9H12O [M+H]+
    # 4b -> 4a (141 spectra; before: 0/0/7/73/298/627/140/16/0/0); no nitrate level moves
    # Scale 0.12.1 (NH4 tracking a tag only: no pin, no 4a fact) moves no level in either set: the uronium set commits
    # no [M+NH4]+ pair (its NH4 rows are [M+H]+ / urea-cluster pairs whose kept NH4 reading already left the split
    # open, gate verdict and text unchanged); 697 would_lift cells (4b / 4a / 3c, both sets) drop 'NH4 tracking'
    # from the split-fact list, nothing else changes
    # The name universe with no universe installed (as nitrate above): the 7 uronium 3c pairs read 4a (C11H16O2,
    # C16H22O4, C18H15OP, C18H34O4, C22H42O4, C24H38O4, C8H18O3 [M+H]+); before: 0/0/7/74/297/627/140/16/0/0
    # Competitors 0.7.2 (as nitrate above) re-orders competitors_left on 1 row (C44H21N3O2 [M+(CH4N2O)H]+); no level
    # The own-line opening (own_line_open, on) touches 8 uronium Cl rows, no level: 7 stay closed with the close note
    # '[own line: Cl: own 37Cl line not in band]' (evidence, split_how), C7H11ClO2 [M+(CH4N2O)H]+ opens on its own
    # 37Cl line and stays 4c (split open between two decompositions; evidence, would_lift, ion_only_why, split_how,
    # nh4_gate, tag_kinds); the same re-cut carries these cells
    "v1_uronium": (1161, "0/0/0/81/297/627/140/16/0/0"),
}


def materialize(name: str, dest: Path) -> Path:
    """The fixture set as a plain run directory (CSV, not gz) under dest."""
    src = FIX / name
    rd = dest / name
    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src)
        out = rd / (str(rel)[:-3] if p.suffix == ".gz" else str(rel))
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".gz":
            with gzip.open(p, "rb") as a, open(out, "wb") as b:
                shutil.copyfileobj(a, b)
        else:
            shutil.copy(p, out)
    return rd


@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("level_fixtures")
    return {s: materialize(s, base) for s in SETS}


@pytest.fixture(scope="module")
def levels(run_dirs):
    return {s: EV.level_source(EV.source_from_run_dir(str(rd))) for s, rd in run_dirs.items()}


@pytest.fixture(scope="module")
def expected():
    return pd.read_csv(EXPECTED, dtype=str, keep_default_na=False)


def _text(frame: pd.DataFrame, cols) -> pd.DataFrame:
    """Columns as the CSV prints them (NaN / NA / None -> '', bools 'True'/'False')."""
    buf = frame[cols].to_csv(index=False)
    return pd.read_csv(pd.io.common.StringIO(buf), dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------- the fixtures
def test_each_fixture_is_a_run_directory_the_stage_reads():
    for s in SETS:
        d = FIX / s
        summary = json.loads((d / "batch_summary.json").read_text())
        assert summary["resolution"]["r_at_200"] >= EV.ORBITRAP_R200        # Orbitrap-class: levelled
        assert {p["sample_id"] for p in summary["per_file"]} == \
            {p.name.split("_")[0] for p in (d / "per_file").glob("*_ledger.csv.gz")}
        assert summary["reflists_context"]["matched"]                       # how the lists were activated
        for p in (d / "per_file").glob("*_ledger.csv.gz"):
            led = pd.read_csv(p, low_memory=False)
            # every row, not only the committed ones: the probes look at every peak
            assert {"M0", "iso_child"} <= set(led["role"]) and len(set(led["role"])) > 2
            assert led["peak_id"].str.fullmatch(r"p\d{5}").all()
        assert (d / "per_file" / "_batch_ts.parquet").is_file() and (d / "merged_ledger.csv.gz").is_file()


def test_the_fixtures_carry_no_internal_identifier():
    """Stand-in ids, no run / site / instrument names (scripts/privacy_scan.py's rules
    over the decompressed text; a 16-letter molecular formula is no id)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import privacy_scan as PS
    import re
    formula = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")
    for p in sorted(FIX.glob("v1_*/**/*")) + [EXPECTED]:
        if p.is_dir() or p.suffix == ".parquet":
            continue
        text = gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text()
        hits = [h for h in PS.scan_text(text, str(p)) if not (h.rule == "mascope-id" and formula.match(h.found))]
        assert not hits, [str(h) for h in hits[:5]]
    for s in SETS:
        ts = pd.read_parquet(FIX / s / "per_file" / "_batch_ts.parquet")
        assert ts["sample_item_id"].str.fullmatch(r"(s\d{2}|t\d{3})").all()


# --------------------------------------------------------------------------- the pinned levels
@pytest.mark.parametrize("name", SETS)
def test_the_core_levels_each_fixture_exactly_as_pinned(name, levels, expected):
    exp = expected[expected["set"] == name].drop(columns="set").reset_index(drop=True)
    got = levels[name].sort_values(["neutral_formula", "adduct"], kind="mergesort")
    got = _text(got, list(exp.columns)).reset_index(drop=True)
    assert len(got) == len(exp) == GOLDEN[name][0]
    assert list(zip(got["neutral_formula"], got["adduct"])) == list(zip(exp["neutral_formula"], exp["adduct"]))
    for c in exp.columns:
        bad = got[c] != exp[c]
        assert not bad.any(), (c, int(bad.sum()), exp.loc[bad, ["neutral_formula", "adduct", c]].head(3).to_dict(
            "records"), got.loc[bad, c].head(3).tolist())


@pytest.mark.parametrize("name", SETS)
def test_the_golden_vector(name, levels):
    lv = levels[name]["evidence_level"].astype(str)
    vec = "/".join(str(int((lv == k).sum())) for k in VECTOR_ORDER.split("/"))
    assert (len(lv), vec) == GOLDEN[name], f"{VECTOR_ORDER}: {vec}"
    # every pair carries one token of the scale and the claim that token implies
    assert set(lv) <= set(SC.LEVELS) | set(SC.BUCKETS)
    assert (levels[name]["claim"] == lv.map(SC.claim_class)).all()


def test_every_named_case_of_the_batches_is_in_the_fixtures(levels):
    """The pairs tests/test_levels_named.py rebuilds synthetically sit in the
    fixtures with the level the core gives them on the real batch."""
    want = {
        # the named cases with no positive fact read 4b on the real batch (the synthetic ones carry a 13C line)
        # the name universe, none installed in the tests: the [M+^NO3]- TFA pair reads 4a (3c needs the universe)
        "v1_nitrate": {("C2HF3O2", "[M+NO3]-"): "4b", ("C2HF3O2", "[M+^NO3]-"): "4a",
                       ("C6H5NO3", "[M-H]-"): "4b", ("C6H5NO4", "[M-H]-"): "4b", ("HBr", "[M+^NO3]-"): "reagent"},
        # the level gradient: the two amines whose split stays open read 4c (the ion formula only)
        "v1_uronium": {("C8H19N", "[M+H]+"): "4c", ("C12H27N", "[M+H]+"): "4b", ("C12H23N", "[M+H]+"): "4a",
                       ("C9H13N", "[M+H]+"): "4c", ("C16H32O2", "[M+H]+"): "4b", ("C18H36O2", "[M+H]+"): "4b",
                       ("C18H34O2", "[M+H]+"): "4b"},
    }
    for s, cases in want.items():
        L = levels[s]
        got = dict(zip(zip(L["neutral_formula"], L["adduct"]), L["evidence_level"]))
        assert {k: got.get(k) for k in cases} == cases, s


def test_the_side_channel_note_and_the_ion_form_flag_print_on_the_real_batch(levels):
    L = levels["v1_nitrate"].set_index(["neutral_formula", "adduct"])
    tfa = L.loc[("C2HF3O2", "[M+NO3]-")]
    assert "[ion form differs: entry = the anion [M-H]-, this pair = [M+NO3]-]" in tfa["named_list"]
    assert "pinned only by the context window" in L.loc[("C6H5NO3", "[M-H]-"), "split_how"]
    hbr = L.loc[("HBr", "[M+^NO3]-")]
    assert hbr["evidence"].startswith("reagent bucket · reagent identity (HBr)") and hbr["claim"] == "reagent"
    U = levels["v1_uronium"].set_index(["neutral_formula", "adduct"])
    assert U.loc[("C12H27N", "[M+H]+"), "split_how"].startswith(
        "NH4 reading inadmissible: no uronium adduct of Y (C12H24 [M+NH4]+ -- no uronium adduct ion of Y present")
    assert U.loc[("C16H32O2", "[M+H]+"), "named_mode_flag"] != ""


# --------------------------------------------------------------------------- the executable reference
def _level_ledger_or_skip():
    """The executable reference: it must run (a crash of its --help fails, never skips); only a missing
    interpreter skips."""
    script = REPO / "scripts" / "level_ledger.py"
    try:
        r = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=120)
    except OSError as e:      # pragma: no cover -- no interpreter to run it with
        pytest.skip(f"scripts/level_ledger.py cannot be started: {e}")
    assert r.returncode == 0, f"scripts/level_ledger.py --help exits {r.returncode}: {r.stderr[-2000:]}"
    assert "--mode" in r.stdout, "scripts/level_ledger.py --help names no --mode (not the evidence scale's script)"
    return script


@pytest.mark.parametrize("name", SETS)
def test_level_ledger_decides_every_fixture_pair_like_the_core(name, run_dirs, levels, tmp_path):
    script = _level_ledger_or_skip()
    out = tmp_path / f"{name}.csv"
    r = subprocess.run([sys.executable, str(script), str(run_dirs[name]), "--out", str(out)],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    ref = pd.read_csv(out, dtype=str, keep_default_na=False)
    core = _text(levels[name], ["neutral_formula", "adduct", *[c for c in ("evidence_level", "would_lift", "claim")
                                                               if c in ref.columns]])
    m = core.merge(ref, on=["neutral_formula", "adduct"], how="outer", suffixes=("", "_script"), indicator=True)
    assert (m["_merge"] == "both").all(), m.loc[m["_merge"] != "both", ["neutral_formula", "adduct", "_merge"]].head()
    for c in ("evidence_level", "would_lift", "claim"):
        if c + "_script" in m.columns:
            bad = m[m[c] != m[c + "_script"]]
            assert bad.empty, (c, len(bad), bad[["neutral_formula", "adduct", c, c + "_script"]].head(5).to_dict(
                "records"))


# --------------------------------------------------------------------------- L1 changes no S / Si row
def _plant_s_si_table(rd: Path, lv: pd.DataFrame) -> str:
    """An hc0-level/3 in-run table in rd/hc0_a1 with one line per S- or Si-carrying row of the level table, each
    requiring its S / Si at the ion's own count, every clause passing, every weak-route reading open, g6 passed."""
    from peaky.assignment.levels import space as SP
    from peaky.chem import chemistry as C
    lines, rows, seen = [], [], set()
    for n, a in zip(lv["neutral_formula"].astype(str), lv["adduct"].astype(str)):
        ion = SP.ion_counts_of(n, a, None)
        neu = C.parse_formula(n) if ion else {}
        els = [el for el in ("S", "Si") if ion.get(el) and neu.get(el)]
        if not els:
            continue
        mz = round(C.ion_mz(n, a), 5)
        if round(mz, 3) not in seen:
            seen.add(round(mz, 3))
            ln = dict(line_mz=mz, n20=8, child_of="", lighter_sibling=False, testable6=False, p6=0,
                      gate_verdict="pass", is_target_b=False, hal_separable=False, n_null=22, sp2=False,
                      v4_partner="", associated_with="")
            for el in ("Cl", "Br", "S", "Si"):
                ln.update({f"req_{el}": el in els, f"n_{el}": ion.get(el, "") if el in els else "",
                           f"null_req_{el}": 0})
            lines.append(ln)
        rows.append(dict(line_mz=mz, neutral_formula=n, adduct=a, own_pass=True, own_m2_testable=True, c_v=True,
                         c_vi=True, usable=";".join(els), routes=";".join(f"{el}:row" for el in els)))
    open_cls = {"22": {"lines": 100, "trials": 2200, "hits": 0, "ub95": 1.4e-3}}
    rn = {el: {"a_class": open_cls, "r_class": open_cls, "r_tw": {"trials": 2200, "hits": 0, "ub95": 1.4e-3}}
          for el in ("Cl", "Br", "S", "Si")}
    side = {"interface": "hc0-level/3", "hc0_version": "t", "run_key": None, "builder": "in-run",
            "untestable_as_pass": True, "g6": "passed", "row_level_ub95": {el: 1.4e-3 for el in rn},
            "target_null": {"trials": 0, "hits": 0, "ub95": None}, "lines_carrying": {},
            "route_null": {}, "row_null": rn, "row_null_reading": "a_class", "row_null_basis": {"set": "own"},
            "reference": {}, "switches": {}, "run_token": "a1"}
    d = rd / "hc0_a1"
    d.mkdir(exist_ok=True)
    (d / "hc0_verdicts.json").write_text(json.dumps(side))
    pd.DataFrame(lines).to_csv(d / "hc0_verdicts.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "hc0_row_evidence.csv", index=False)
    return str(d)


@pytest.mark.parametrize("name", SETS)
def test_a1_the_routes_step_changes_no_s_or_si_row(name, run_dirs, levels):
    """The ladder assertion on the fixtures: with a planted HC0 table that would open the S / Si of
    every S- or Si-carrying row, L1 (hc0_routes on, under each weak-route reading) changes no such row against L0
    (the routes off, the same table): those rows are plausible unopened, so the opening never runs for them."""
    from peaky.assignment.levels import hc0 as HC0
    d = _plant_s_si_table(run_dirs[name], levels[name])
    T = HC0.load_in_run(d, "a1")
    assert len(T.lines), "the fixture carries S / Si rows"

    def level(opts):
        src = EV.source_from_run_dir(str(run_dirs[name]))
        src.hc0_table = HC0.load_in_run(d, "a1")
        src.level_options = opts
        return EV.level_source(src)

    l0 = level({"hc0_routes": "off"})
    for reading in HC0.ROW_NULL_READINGS:
        ch = HC0.ladder_s_si_changes(l0, level({"hc0_routes": "on", "hc0_rownull": reading}))
        assert ch.empty, ch.to_string()
