"""The TOF test set's facts and ceilings beyond the window (levels.source.tof_pair_facts / window_disclosure,
levels.routes.route_calibration, levels.decide, levels.space.open_window, levels.competitors.q1_pass): two routes
co-varying beyond the run's common trend at the run's own calibrated bar are a positive fact (never for an N / Br
neutral: the HNO3 / HBr twin); a TOF 3c needs a positive fact; a silicon reading off any siloxane chain reads at
most 5a and the shadow space opens no silicon family without one; a level resting on the context window says so;
pass A in parallel equals pass A in one process. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment import degeneracy as DG
from peaky.assignment import evidence as EV
from peaky.assignment import ledger as L
from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import context as CX
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import source as SRC
from peaky.assignment.levels import space as SP
from peaky.chem import chemistry as C
from tests.test_levels_tof import ORBI, TOF, _summary

ROUTES = ("[M-H]-", "[M+NO3]-")
ACIDS = [f"C{k}H{2 * k - 2}O4" for k in range(3, 13)]       # a homologous series: each one's +-CH2 neighbour is in it


def _ion(n, a):
    c = C.parse_formula(n)
    for k, v in C.adduct_group(a).items():
        c[k] = c.get(k, 0) + v
    return C.format_formula({k: v for k, v in c.items() if v}) + "-"


def _ledger(rows, tier=None, ppm=0.0, height=1e5):
    led = L.new_ledger(pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(rows))],
                                     "mz": [C.ion_mz(n, a) * (1 + ppm * 1e-6) for n, a in rows],
                                     "height": [height] * len(rows)}))
    for i, (n, a) in enumerate(rows):
        L.commit_assignment(led, f"p{i}", neutral_formula=n, adduct=a, ion_formula=_ion(n, a), ion_score=0.9,
                            compound_score=0.9, ppm_error=0.0, pass_no=1, method="cheminfo+grid",
                            confidence="Good", commentary="x")
    if tier:
        led["tier"] = np.where(led["role"] == "M0", tier, led["tier"])
    return led


def _ts(neutrals, *, own_signal=True, seed=3, spectra=60):
    """Per-spectrum heights: a strong common trend for every series, plus (``own_signal``) one walk per neutral
    shared by its two routes -- or (not) one walk shared by every series, which the common mode removes."""
    rng = np.random.default_rng(seed)
    trend = np.cumsum(rng.normal(0, 0.5, spectra))
    shared = np.cumsum(rng.normal(0, 0.3, spectra))
    rows = []
    for n in neutrals:
        own = np.cumsum(rng.normal(0, 0.3, spectra)) if own_signal else shared
        for a in ROUTES:
            h = np.exp(10 + trend + own + rng.normal(0, 0.05, spectra))
            rows += [dict(sample_item_id=f"s{j}", role="M0", neutral_formula=n, adduct=a, height=float(h[j]))
                     for j in range(spectra)]
    return pd.DataFrame(rows)


def _level(rows, summary, ts=None, tier=None, ppm=0.0, height=1e5):
    src = EV.source_from_frames({"f1": _ledger(rows, tier, ppm, height)},
                                run_inputs=SRC.RunInputs(summary=summary, ts=ts), mode="adapted")
    return EV.level_source(src).set_index(["neutral_formula", "adduct"])


# --------------------------------------------------------------------------- the route fact
def test_the_run_calibrates_its_route_bar_against_formula_neighbours():
    cal = RT.route_calibration(RT.cm_groups(RT.ts_groups(_ts(ACIDS))), *ROUTES)
    assert cal["n"] == len(ACIDS) and cal["bar"] == RT.ROUTE_FACT_GRID[0]
    assert cal["lr"] >= RT.ROUTE_FACT_LR and "run bar r >= 0.50" in RT.calibration_text(cal)
    # co-variation that is only the run's common behaviour is no evidence: the common mode takes it away
    flat = RT.route_calibration(RT.cm_groups(RT.ts_groups(_ts(ACIDS, own_signal=False))), *ROUTES)
    assert flat["bar"] is None and RT.calibration_text(flat).startswith("no route bar")


def test_co_varying_routes_lift_a_pinned_tof_pair_to_4a_and_never_a_twin_capable_one():
    neu = ACIDS + ["C5H9NO5"]
    out = _level([(n, a) for n in neu for a in ROUTES], _summary(TOF), ts=_ts(neu))
    mh = out.loc[("C5H8O4", "[M-H]-")]
    assert mh.evidence_level == "4a" and "two routes co-vary beyond the run's common trend" in mh.positive_fact
    # the cluster carries the fact too, but its split stays open on the HNO3 twin (deprotonated X + HNO3)
    cl = out.loc[("C5H8O4", "[M+NO3]-")]
    assert cl.evidence_level == "4c" and not cl.split_pinned and cl.tof_route_fact and cl.route_fact == cl.tof_route_fact
    # an N neutral's [M-H]- is also (M - HNO3).NO3-: no route fact
    assert out.loc[("C5H9NO5", "[M-H]-"), "tof_route_fact"] == ""
    assert out.loc[("C5H9NO5", "[M-H]-"), "evidence_level"] != "4a"


def test_without_a_run_bar_there_is_no_route_fact():
    out = _level([(n, a) for n in ACIDS for a in ROUTES], _summary(TOF), ts=_ts(ACIDS, own_signal=False))
    assert (out["tof_route_fact"] == "").all()
    assert out.loc[("C5H8O4", "[M-H]-"), "evidence_level"] == "4b"
    assert out.loc[("C5H8O4", "[M-H]-"), "would_lift"].startswith(DC.TOF_4A_LIFT)


def test_an_orbitrap_reads_the_route_fact_by_the_same_rule():
    """The second ion route is one rule on both instruments -- two routes
    co-varying beyond the run's common trend at the run's own calibrated bar are a 4a fact (they pin nothing). On an
    Orbitrap it read as a tag only before."""
    neu = ACIDS + ["C5H9NO5"]
    # M0 at 2x the file's gate: its 13C line is below detection (the synthetic file carries no isotope line)
    out = _level([(n, a) for n in neu for a in ROUTES], _summary(ORBI), ts=_ts(neu), height=2e3)
    mh = out.loc[("C5H8O4", "[M-H]-")]
    assert mh.evidence_level == "4a" and "two routes co-vary beyond the run's common trend" in mh.positive_fact
    assert mh.route_fact.startswith("two routes co-vary beyond the run's common trend: [M-H]- + [M+NO3]-")
    assert out.loc[("C5H9NO5", "[M-H]-"), "route_fact"] == ""        # the HNO3 twin: never for an N neutral
    assert "tof_route_fact" not in out.columns and "window_outside" not in out.columns   # TOF-only columns


def test_an_orbitrap_without_a_run_bar_has_no_route_fact():
    out = _level([(n, a) for n in ACIDS for a in ROUTES], _summary(ORBI), ts=_ts(ACIDS, own_signal=False), height=2e3)
    assert (out["route_fact"] == "").all() and "4a" not in set(out["evidence_level"])
    assert out.loc[("C5H8O4", "[M-H]-"), "evidence_level"] == "4b"


# --------------------------------------------------------------------------- 3c
def test_a_tof_3c_needs_a_positive_fact():
    rows = [("C2HF3O2", "[M-H]-")]
    for res, want in ((ORBI, "4b"), (TOF, "4b")):          # one 3c rule -- on 4a, on every instrument
        s = _summary(res)
        s["reflists_active"] = [["contaminants_keller2008", "2008.2"]]
        r = _level(rows, s).loc[("C2HF3O2", "[M-H]-")]
        assert r.evidence_level == want, (res, r.evidence)
    # no universe installed: the rule's own 3c text (the pre-universe "3c needs a positive fact beside the named entry"
    # is untrue: under the universe rule a fact gives 4a, and 3c needs one named compound)
    assert NM.would_lift_3c(None, False) in r.would_lift and DC.TOF_3C_NEEDS_FACT not in r.would_lift


# --------------------------------------------------------------------------- silicon
def test_a_tof_silicon_reading_reads_at_most_5a_unless_on_a_siloxane_chain():
    out = _level([("C2H8O2Si", "[M+NO3]-"), ("C9H14O4", "[M-H]-")], _summary(TOF))
    si = out.loc[("C2H8O2Si", "[M+NO3]-")]
    assert si.evidence_level == "5a" and "silicon unconfirmable on a TOF" in si.tags
    assert si.would_lift == DC.TOF_SILICON_WHY or "silicon" in si.evidence
    chain = [("C2H6OSi", "[M+NO3]-"), ("C4H12O2Si2", "[M+NO3]-"), ("C6H18O3Si3", "[M+NO3]-")]
    out = _level(chain, _summary(TOF), tier="Assigned")
    assert not out["tags"].str.contains("silicon unconfirmable").any()
    assert not out["tof_silicon"].any()


def test_the_tof_shadow_space_opens_no_unevidenced_silicon_family():
    # a family raises only a context cap that is ZERO (degeneracy.space_profiles): the TOF's Si cap of 0 would let an
    # opened, unevidenced siloxane / PDMS family put Si6 / Si12 readings (and their mixtures) into the shadow
    tof_ctx = CX.run_space_args(_summary(TOF))[1]
    assert len(DG.space_profiles(tof_ctx, ("siloxane", "pdms"))) == 3
    sp, sh = CX.level_spaces(_summary(TOF), (), ("siloxane", "pdms", "organosulfate"))
    assert sp.space_reason("C4H12O2Si2") is not None and (sh is None or sh.space_reason("CH8O2SSi6") is not None)
    # an evidenced siloxane family (its chain) opens silicon in the level space as before
    sp, _sh = CX.level_spaces(_summary(TOF), ("siloxane",), ("siloxane",))
    assert sp.space_reason("C4H12O2Si2") is None
    assert CX.chain_members(["C2H6OSi", "C4H12O2Si2", "C6H18O3Si3", "C9H14O4"], CX.SILOXANE_STEP, "Si", 3) == \
        frozenset({"C2H6OSi", "C4H12O2Si2", "C6H18O3Si3"})


# --------------------------------------------------------------------------- the window
def test_the_open_window_space_admits_only_what_the_window_keeps_out():
    sp = SP.Space("NO3", "ambient-air", [], ())
    assert sp.space_reason("C13H8O2S") is not None and sp.open_window().space_reason("C13H8O2S") is None
    assert sp.open_window().space_reason("C5H3F5O") is not None          # an element cap still holds
    assert sp.open_window() is sp.open_window()


def test_a_tof_level_resting_on_the_context_window_says_so():
    r = _level([("C6H8O5", "[M+NO3]-")], _summary(TOF)).loc[("C6H8O5", "[M+NO3]-")]
    assert r.evidence_level == "4c"          # split open: the ion only (the level gradient); the window still disclosed
    assert "C6H14BrN3O [M-H]-" in r.window_outside
    assert "ion unique only within the ambient-air context window" in r.tags and r.evidence.endswith(r.tags.split(" | ")[-1])
    assert SRC.WINDOW_TAG_KIND in r.tag_kinds


# --------------------------------------------------------------------------- the pair's own window
def test_a_pair_whose_files_disagree_with_its_pooled_position_gets_a_wider_window():
    led = _ledger([("C9H14O4", "[M-H]-")])
    ctx = CX.build_run_context(_summary(TOF), {"f1": led}, CX.run_windows(_summary(TOF), {"f1": led}), nmin=1)
    mz = 200.0
    assert ctx.pair_window(mz, ()) == ctx.window_at(mz)
    agree = [dict(mz=mz * (1 + e * 1e-6)) for e in (-0.5, 0.0, 0.5, 0.2)]
    assert ctx.pair_window(mz, agree)[1] == pytest.approx(ctx.window_at(mz)[1], abs=0.1)
    off = [dict(mz=mz * (1 - e * 1e-6)) for e in (5.5, 6.0, 6.5, 6.2)]     # files 6 ppm below the pooled position
    assert ctx.pair_window(mz, off)[1] == pytest.approx(np.hypot(2.0, 6.05), abs=0.3)
    # the merged time series' position 6 ppm above the pooled one: as uncertain
    assert ctx.pair_window(mz, (), ts_mz=mz * (1 + 6e-6))[1] == pytest.approx(np.hypot(2.0, 6.0), abs=0.05)
    octx = CX.build_run_context(_summary(ORBI), {"f1": led}, CX.run_windows(_summary(ORBI), {"f1": led}), nmin=1)
    assert octx.pair_window(mz, off) == octx.window_at(mz)
    assert octx.pair_window(mz, off, ts_mz=mz * (1 + 6e-6)) == octx.window_at(mz)


def test_the_acid_twin_opens_a_tof_cluster_split_even_over_an_element_cap():
    """HIO3.NO3- is the deprotonated HIO3 + HNO3; the twin's iodine is over the context's budget, yet on a TOF it is a
    reading of the same ion; an Orbitrap pins the split as before."""
    tof = _level([("HIO3", "[M+NO3]-")], _summary(TOF)).loc[("HIO3", "[M+NO3]-")]
    assert not tof.split_pinned and "H2INO6 [M-H]-" in tof.split_how
    orbi = _level([("HIO3", "[M+NO3]-")], _summary(ORBI)).loc[("HIO3", "[M+NO3]-")]
    assert orbi.split_pinned


def test_a_tof_reading_whose_own_mass_is_off_its_window_reads_at_most_5a():
    r = _level([("C9H14O4", "[M-H]-")], _summary(TOF), ppm=25.0).loc[("C9H14O4", "[M-H]-")]
    assert r.tof_off_window and r.evidence_level == "5a"
    assert "committed reading outside its calibrated window (TOF): 5a ceiling" in r.tags
    r = _level([("C9H14O4", "[M-H]-")], _summary(TOF)).loc[("C9H14O4", "[M-H]-")]
    assert not r.tof_off_window


# --------------------------------------------------------------------------- pass A in parallel
def _same(a, b) -> bool:
    """Deep equality with NaN == NaN."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (np.isnan(a) and np.isnan(b))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.all((a == b) | (pd.isna(a) & pd.isna(b))))
    return a == b


def test_pass_a_in_parallel_equals_pass_a_in_one_process(monkeypatch):
    rows = [(n, a) for n in ACIDS for a in ROUTES]
    led = _ledger(rows)
    s = _summary(TOF)
    src = EV.source_from_frames({"f1": led}, run_inputs=SRC.RunInputs(summary=s), mode="adapted")
    facts = SRC.pair_facts(src)
    ctx = SRC.context_of(src)
    pairs = CP.pairs_from_files(src.per_file, facts)
    one = CP.q1_pass(ctx, pairs, src.nmin, jobs=1)
    monkeypatch.setattr(CP, "PAR_MIN_PAIRS", 1)
    monkeypatch.setattr(CP, "PAR_CHUNK", 3)
    seen = []
    par = CP.q1_pass(ctx, pairs, src.nmin, jobs=2, progress=lambda i, n, t: seen.append(i))
    assert list(par) == list(one) and _same(par, one)
    assert seen[-1] == len(pairs)
    monkeypatch.setenv("PEAKY_LEVEL_JOBS", "3")
    assert CP.q1_jobs() == 3 and CP.q1_jobs(1) == 1
