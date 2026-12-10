"""On the urea (uronium) profile, a urea-cluster row M [M+(CH4N2O)H]+ whose split is open only between the
cluster of M and the covalent reading M+CH4N2O [M+H]+ (the X+urea isobar) is SETTLED as the cluster by its [M+H]+
partner (levels.clusterpartner) when (a) the partner M [M+H]+ is a committed row whose level, with the rule off and
without this pair's route fact, is 4b or better and does not rest on this pair otherwise; (b) the two time series
correlate, r >= cluster_partner_min_r over >= cluster_partner_min_points shared spectra (the common trend
removed by default, or raw: cluster_partner_r; presence in the same files alone never settles); (c) the cluster
reading passes its own tests (M plausible, no isotope or label veto, no testable own line missing); (d) no third
plausible decomposition is left; (e) the covalent reading has no committed row or correlated partner of its own.
The settle is an overlay after the internal pass, applied only where the open split is the row's only hold: no other
row moves.

A level option, default off (cluster_partner=on|off, cluster_partner_min_r, cluster_partner_min_points,
cluster_partner_r); off is the
scale before it byte for byte. Only the urea profile's cluster adduct is in scope: a nitrate-type X.NO3- / X+HNO3
[M-H]- pair is untouched. Synthetic formulas and time series, offline.

The reference script's restatement of the rule (scripts/level_ledger.py: cluster_partner_rule and its overlay in
decide) is tested here only, by the engine == script cases of this file; the level-ledger tests do not run it with
the option on."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import level_ledger as LL  # noqa: E402
from peaky.assignment.levels import clusterpartner as CPT  # noqa: E402
from peaky.assignment.levels import competitors as CP  # noqa: E402
from peaky.assignment.levels import decide as DC  # noqa: E402
from peaky.assignment.levels import naming as NM  # noqa: E402
from peaky.assignment.levels import routes as RT  # noqa: E402
from peaky.assignment.levels import scale as SC  # noqa: E402
from peaky.assignment.levels import space as SP  # noqa: E402
from peaky.chem import chemistry as C  # noqa: E402

UR = ["[M+H]+", "[M+(CH4N2O)H]+", "[M+NH4]+"]
NO3 = ["[M+NO3]-", "[M-H]-"]
CLU, PROT = "[M+(CH4N2O)H]+", "[M+H]+"
ON = {"cluster_partner": "on"}
M = "C8H10O2"            # a CHO neutral: cluster M [M+(CH4N2O)H]+ = covalent C9H14N2O3 [M+H]+
MCL = "C8H9ClO2"         # a Cl1 neutral the uronium space opens per row on its own 37Cl line (the own-line opening)
MCL2 = "C9H10Cl2O"       # a Cl2 neutral


class _Ctx:
    """The slice of a RunContext the decision reads (opened rows as RunContext.decompositions)."""

    def __init__(self, reagent="Ur", context="uronium", decomp=UR):
        self.space = SP.Space(reagent, context, [], ())
        self.decomp_adducts = list(decomp)
        self.engine_channels = list(self.space.adducts)
        self.labelled = False
        self.alien = frozenset()
        self.tof_axis = None

    def decompositions(self, counts, n, a, adducts=None, *, opened=None):
        sp = self.space if opened is None else self.space.opened(opened.els, opened.min_c,
                                                                 vk_sets=getattr(opened, "vk_sets", frozenset()))
        return SP.decompositions(sp, counts, n, a, self.decomp_adducts if adducts is None else adducts)


class _NoLists:
    def hits(self, neutral):
        return []

    def mode_flag(self, *a):
        return ""

    def context(self, hits):
        return ""

    def context_source(self, hits):
        return "registry: pass-0 registry"


class _Gate:
    """The amine gate by hand: every NH4 reading is dropped (parent channels absent), ``keep`` = the Y it keeps;
    every Y's uronium adduct ion is present (the admissibility rule removes none)."""

    def __init__(self, keep=()):
        self.keep = set(keep)
        self.word = "uronium"

    def __call__(self, X):
        if X in self.keep:
            return dict(kept=True, track=False, verdict="protected", r=np.nan, ov=0, how="protected identity")
        return dict(kept=False, track=False, verdict="presence-reread", r=np.nan, ov=0, how="parent channels absent",
                    amine="C1H5N")

    def nh4_admissibility(self, Y):
        return dict(ok=True, why="uronium adduct ion present: [M+H]+ m/z 100.0000 as X [M+H]+ (merged)",
                    present=["[M+H]+"], testable=["[M+H]+"], own_name=True)


ROW = dict(ion="", height=1e5, n_files_obs=3, iso_veto=False, label_veto=False, lowconf=False, below=False,
           ion_only=False, tied=False, committed_contradicted=False, committed_reasons="", no_comp_info=False,
           ion_only_reading=False, lead_fact=False, committed_matched="C", committed_matched_lines="13C",
           committed_tested_lines="13C", committed_plausible=True, n_excl_iso=0, n_competitors=0)


def _row(n, a, **kw):
    return dict(neutral_formula=n, adduct=a, **kw)


def _cl(lines="13C|37Cl", tested=None):
    """The fields of a Cl reading whose own 37Cl line is in band (the uronium space budgets Cl at zero)."""
    return dict(committed_matched="C,Cl", committed_matched_lines=lines,
                committed_tested_lines=lines if tested is None else tested, committed_plausible=False)


#: flat background ions added to every synthetic time series (`_ts`): each spectrum's median log height is then
#: theirs, constant, so the r with the common trend removed (the rule's default r) equals the raw r of a pair
FLAT_IONS = 40


def _ts(series: dict, flat: int = FLAT_IONS):
    """The batch time-series groups (routes.ts_groups) of {(neutral, adduct): [heights]} over shared spectra, with
    ``flat`` constant background ions (C30H{k}O10 [M+H]+, none of them a row)."""
    rows = []
    npts = max((len(hs) for hs in series.values()), default=0)
    series = {**series, **{(f"C30H{2 + 2 * k}O10", PROT): [1e4] * npts for k in range(flat if npts else 0)}}
    for (n, a), hs in series.items():
        rows += [dict(sample_item_id=f"t{j:03d}", role="M0", neutral_formula=n, adduct=a, height=float(h))
                 for j, h in enumerate(hs) if h is not None]
    return RT.ts_groups(pd.DataFrame(rows)) if rows else None


def _corr(npts: int, r: float, seed: int = 3):
    """Two log-height series of correlation ~r over npts spectra."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=npts)
    y = r * x + np.sqrt(max(0.0, 1 - r * r)) * rng.normal(size=npts)
    return list(np.exp(8 + x)), list(np.exp(7 + y))


def _prepared(rows, *, ts=None, opts=None, ctx=None, gate="drop", pol="positive", nfiles=1):
    ctx = ctx or _Ctx()
    P = pd.DataFrame([{**ROW, "mz": C.ion_mz(r["neutral_formula"], r["adduct"]), **r} for r in rows])
    cm = pd.DataFrame(columns=list(CP.COMP_COLUMNS))
    pf = {f"f{k}": pd.DataFrame(dict(role="M0", neutral_formula=P["neutral_formula"], adduct=P["adduct"],
                                     method="grid", height=1e5, mz=P["mz"])) for k in range(1, nfiles + 1)}
    S = DC.Prepared(name="t", P=P, comps=cm, pf=pf, ctx=ctx, lists=_NoLists(), ts=ts, tol_ppm=1.0, pol=pol,
                    run_classes=DC.run_classes_of(ctx.engine_channels), below={}, alien=frozenset(), arm=False,
                    skip_m0=frozenset(), gate=_Gate() if gate == "drop" else gate, lead_by={})
    S.level_options = NM.options(opts)
    return S


def _decide(S):
    res = DC.inpass(S, None)
    rec = DC.records(S, res, DC.inpass_texts(S, res), DC.relevel(S, res))
    rec["claim"] = rec["evidence_level"].map(SC.claim_class)
    return rec


def _engine(S):
    """The engine's order (source.level_source): the rule-off pass gives the partners' levels, then the decision."""
    CPT.attach(S, lambda: _decide(S))
    return _decide(S)


def _pair(n=M, *, r=0.99, npts=40, cl_kw=None, pr_kw=None, extra=(), ts=True, flat=FLAT_IONS, **kw):
    hc, hp = _corr(npts, r)
    rows = [_row(n, CLU, **(cl_kw or {})), _row(n, PROT, **(pr_kw or {})), *extra]
    series = {(n, CLU): hc, (n, PROT): hp} if ts else {}
    return _prepared(rows, ts=_ts(series, flat), **kw)


def _get(rec, n, a):
    return rec.set_index(["neutral_formula", "adduct"]).loc[(n, a)]


def _base_split_is_open_between_the_two(S):
    off = _decide(_copy_off(S))
    c = _get(off, M, CLU)
    assert not c.split_pinned and c.split_how.startswith("2 decompositions: ")
    assert f"C9H14N2O3 {PROT}" in c.split_how


def _copy_off(S):
    S.level_options = NM.options({**S.level_options, "cluster_partner": "off"})
    return S


# --------------------------------------------------------------------------- the options
def test_the_option_defaults_off_and_its_thresholds_are_recorded_as_strings():
    o = NM.options(None)
    assert o["cluster_partner"] == "off"
    assert o["cluster_partner_min_r"] == CPT.DEFAULT_MIN_R and o["cluster_partner_min_points"] == CPT.DEFAULT_MIN_POINTS
    assert all(isinstance(o[k], str) for k in ("cluster_partner", "cluster_partner_min_r", "cluster_partner_min_points"))
    n = NM.options({"cluster_partner": " ON ", "cluster_partner_min_r": "0.950", "cluster_partner_min_points": "040"})
    assert (n["cluster_partner"], n["cluster_partner_min_r"], n["cluster_partner_min_points"]) == ("on", "0.95", "40")
    # the retired cluster_split option (no rule read it) is a different key and is never recorded
    assert "cluster_split" not in o


@pytest.mark.parametrize("key,val", [("cluster_partner", "maybe"), ("cluster_partner", ""),
                                     ("cluster_partner_min_r", "abc"), ("cluster_partner_min_r", "1.5"),
                                     ("cluster_partner_min_r", "0"), ("cluster_partner_min_r", "-0.5"),
                                     ("cluster_partner_min_r", "nan"), ("cluster_partner_min_points", "2"),
                                     ("cluster_partner_min_points", "x"), ("cluster_partner_min_points", "12.5"),
                                     ("cluster_partner_min_points", "-30"),
                                     ("cluster_partner_min_points", "\u0663\u0660"),
                                     ("cluster_partner_min_points", "1000001"), ("cluster_partner_min_r", "0_9"),
                                     ("cluster_partner_min_r", "\uff10.\uff19"), ("cluster_partner_r", "pearson"),
                                     ("cluster_partner_r", "")])
def test_bad_option_values_are_refused(key, val):
    with pytest.raises(ValueError, match=key):
        NM.options({key: val})


def test_the_cli_refuses_a_bad_value_before_any_run():
    from types import SimpleNamespace

    from peaky import cli
    with pytest.raises(SystemExit, match=r"\[level-options\].*cluster_partner_min_r"):
        cli._level_options_arg(SimpleNamespace(level_options="cluster_partner=on,cluster_partner_min_r=2"))
    assert cli._level_options_arg(SimpleNamespace(level_options="cluster_partner=on")) == {"cluster_partner": "on"}


def test_a_names_only_relevel_refuses_the_rule_on(tmp_path):
    """relevel --names-only recomputes no split: asking it for cluster_partner=on is refused (a full relevel
    applies it)."""
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError, match="cluster_partner"):
        CF.rename_run(str(tmp_path / "run"), out_dir=str(tmp_path / "out"), level_options={"cluster_partner": "on"})


# --------------------------------------------------------------------------- settled
def test_a_correlated_4b_or_better_partner_settles_the_cluster():
    S = _pair(opts=ON)
    _base_split_is_open_between_the_two(_pair())
    rec = _engine(S)
    c, p = _get(rec, M, CLU), _get(rec, M, PROT)
    assert p.evidence_level == "4a" and p.split_pinned
    assert c.split_pinned and c.evidence_level == "4a"
    assert c.split_how.startswith(f"settled as the cluster by its [M+H]+ partner ({M} [M+H]+ at 4a, r 0.9")
    assert "2 decompositions: " in c.split_how and f"C9H14N2O3 {PROT}" in c.split_how
    cp = c.cluster_partner
    assert cp.startswith(f"settled: partner {M} [M+H]+ at 4a; r 0.9") and "(common trend removed) over 40 points" in cp
    assert cp.endswith("; 1 co-file")
    assert CPT.NO_OWN_LINE_NOTE not in cp      # its own 13C line was tested and is in band
    assert p.cluster_partner == ""            # the [M+H]+ row itself is out of scope


def test_the_threshold_options_are_read():
    """r 0.99 over 12 spectra: below the default point minimum, settled with cluster_partner_min_points=12."""
    assert int(CPT.DEFAULT_MIN_POINTS) > 12
    c = _get(_engine(_pair(npts=12, opts=ON)), M, CLU)
    assert not c.split_pinned and "points" in c.cluster_partner and c.cluster_partner.startswith("not settled")
    c = _get(_engine(_pair(npts=12, opts={**ON, "cluster_partner_min_points": "12"})), M, CLU)
    assert c.split_pinned and c.cluster_partner.startswith("settled")
    c = _get(_engine(_pair(r=0.95, opts={**ON, "cluster_partner_min_r": "0.99"})), M, CLU)
    assert not c.split_pinned and "below" in c.cluster_partner


def test_a_cl_cluster_opened_on_its_own_line_settles_like_the_target_rows():
    S = _pair(MCL, cl_kw=_cl(), pr_kw=_cl(), opts=ON)
    rec = _engine(S)
    c = _get(rec, MCL, CLU)
    assert c.split_pinned and c.evidence_level == "4a" and c.inpass_why == DC.OPENED_WHY
    assert "element opened by its own line: Cl1" in c.split_how and c.cluster_partner.startswith("settled")


# --------------------------------------------------------------------------- not settled
def test_co_presence_with_a_low_r_does_not_settle():
    c = _get(_engine(_pair(r=0.5, opts=ON, nfiles=3)), M, CLU)
    assert not c.split_pinned and c.evidence_level == "4c"
    assert c.cluster_partner.startswith("not settled (r 0.") and "below" in c.cluster_partner
    assert "3 co-files" in c.cluster_partner


def test_presence_alone_without_a_time_series_never_settles():
    c = _get(_engine(_pair(ts=False, opts=ON, nfiles=3)), M, CLU)
    assert not c.split_pinned and "no shared time series" in c.cluster_partner


def test_too_few_points_does_not_settle():
    c = _get(_engine(_pair(npts=20, opts=ON)), M, CLU)
    assert not c.split_pinned and c.evidence_level == "4c"
    assert "20 points" in c.cluster_partner and c.cluster_partner.startswith("not settled")


def test_a_partner_below_4b_does_not_settle():
    # the partner's own split is open: an NH4 reading of Y = M - NH3 kept by the gate (an N-carrying M)
    n = "C8H11NO2"
    S = _pair(n, opts=ON, gate=_Gate(keep={"C8H8O2"}))
    rec = _engine(S)
    p, c = _get(rec, n, PROT), _get(rec, n, CLU)
    assert p.evidence_level == "4c"
    assert not c.split_pinned and "partner" in c.cluster_partner and "at 4c" in c.cluster_partner


def test_a_pinned_partner_at_4c_does_not_settle():
    """An ion-only [M+H]+ reading: the partner's split is pinned but its level is 4c, below 4b; engine and script agree."""
    S = _pair(pr_kw=dict(ion_only_reading=True), opts=ON)
    rec = _engine(S)
    p, c = _get(rec, M, PROT), _get(rec, M, CLU)
    assert p.evidence_level == "4c" and p.split_pinned
    assert not c.split_pinned and "not settled (partner at 4c, not 4b or better without this pair)" in c.cluster_partner
    mine = LL.decide(_pair(pr_kw=dict(ion_only_reading=True), opts=ON))
    m = _get(mine, M, CLU)
    assert m.cluster_partner == c.cluster_partner and m.evidence_level == c.evidence_level


def test_a_partner_with_only_this_pair_s_route_fact_is_judged_without_it():
    """The partner's own route fact through this pair is taken off before its level is read: pinned by its only
    decomposition it is 4b without the pair, and the cluster settles (the partner row itself keeps its 4a)."""
    fact = f"two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99"
    S = _pair(pr_kw=dict(committed_matched="", committed_matched_lines="", route_fact=fact), opts=ON)
    rec = _engine(S)
    p, c = _get(rec, M, PROT), _get(rec, M, CLU)
    assert p.evidence_level == "4a" and CLU in p.positive_fact
    assert c.split_pinned and c.cluster_partner.startswith(f"settled: partner {M} [M+H]+ at 4b;")


def test_the_rests_on_test_reads_each_fact_the_pair_can_make():
    f = CPT.rests_on_pair
    kw = dict(neutral=M)
    assert f(inpass_level="4b", inpass_why="split pinned, no positive fact", n_series_excl=0,
             split_text="only decomposition", positive_fact="", cluster_anchor=False, **kw) == ""
    # the in-pass routes token sets no level of its own: alone it is no rest; under a series exclusion it is
    assert f(inpass_level=SC.INPASS_ROUTES, inpass_why="routes", n_series_excl=0, split_text="", positive_fact="",
             cluster_anchor=False, **kw) == ""
    assert "two-routes" in f(inpass_level=SC.INPASS_ROUTES, inpass_why="routes", n_series_excl=2, split_text="",
                             positive_fact="", cluster_anchor=False, **kw)
    assert "series" in f(inpass_level="4a", inpass_why="split pinned + positive fact", n_series_excl=1,
                         split_text="", positive_fact="", cluster_anchor=True, **kw)
    assert f(inpass_level="4a", inpass_why="split pinned + positive fact", n_series_excl=1, split_text="",
             positive_fact="", cluster_anchor=False, **kw) == ""
    assert "MS2" in f(inpass_level="5a", inpass_why="competitors left (1)", n_series_excl=0, split_text="",
                      positive_fact="", cluster_anchor=False, **kw)
    # this pair's ion or this pair's route clause rests; another neutral's urea-cluster ion does not
    assert "this pair's ion" in f(inpass_level="4a", inpass_why="x", n_series_excl=0, split_text="",
                                  positive_fact=f"MS2 release: same neutral through the other reagent {M} {CLU}",
                                  cluster_anchor=False, **kw)
    assert "this pair's route clause" in f(
        inpass_level="4a", inpass_why="x", n_series_excl=0, split_text="", cluster_anchor=False,
        positive_fact=f"split: two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99", **kw)
    assert f(inpass_level="4a", inpass_why="x", n_series_excl=0, cluster_anchor=False, positive_fact="",
             split_text=f"only decomposition; C7H6O {CLU} not plausible", **kw) == ""
    assert f(inpass_level="4a", inpass_why="x", n_series_excl=0, split_text="", cluster_anchor=False,
             positive_fact=f"MS2 release: C7H6O {CLU}", **kw) == ""


def test_a_third_plausible_decomposition_does_not_settle():
    # the gate keeps the NH4 reading of the cluster ion (Y = M + CHNO): three readings stay
    S = _pair(opts=ON, gate=_Gate(keep={"C9H11NO3"}))
    c = _get(_engine(S), M, CLU)
    assert not c.split_pinned and c.split_how.startswith("3 decompositions: ")
    assert c.cluster_partner.startswith("not settled (a third plausible decomposition is left")


def test_a_cl2_cluster_whose_testable_2x37cl_line_is_not_in_band_does_not_settle():
    S = _pair(MCL2, cl_kw=_cl(lines="13C|37Cl", tested="13C|37Cl|2x37Cl"),
              pr_kw=_cl(lines="13C|37Cl|2x37Cl"), opts=ON)
    c = _get(_engine(S), MCL2, CLU)
    assert not c.split_pinned and c.evidence_level == "4c"
    # the own-line opening keeps the Cl2 row closed: its split is decided before the rule
    assert c.cluster_partner.startswith(
        "not reached (the split is open before the rule: committed neutral not plausible")


def test_a_testable_own_line_missing_does_not_settle_a_plausible_cluster():
    S = _pair(cl_kw=dict(committed_matched="", committed_matched_lines="", committed_tested_lines="13C"), opts=ON)
    c = _get(_engine(S), M, CLU)
    assert not c.split_pinned and "13C" in c.cluster_partner and "testable but not in band" in c.cluster_partner


def test_own_lines_that_contradict_the_cluster_do_not_settle():
    assert "contradict" in CPT.own_line_gap(dict(committed_contradicted=True))
    assert CPT.own_line_gap(dict(committed_matched_lines="13C|37Cl|2x37Cl",
                                 committed_tested_lines="13C|37Cl|2x37Cl")) == ""
    assert "2x37Cl" in CPT.own_line_gap(dict(committed_matched_lines="13C|37Cl",
                                             committed_tested_lines="13C|37Cl|2x37Cl"))


# --------------------------------------------------------------------------- nitrate-type pairs untouched
def test_a_nitrate_cluster_and_its_acid_isobar_are_untouched():
    x = "C10H16O4"
    ctx = _Ctx("NO3", "ambient-air", NO3)
    hc, hp = _corr(40, 0.999)
    rows = [_row(x, "[M+NO3]-"), _row(x, "[M-H]-")]

    def lv(opts):
        S = _prepared(rows, ts=_ts({(x, "[M+NO3]-"): hc, (x, "[M-H]-"): hp}), ctx=ctx, gate=None, pol="negative",
                      opts=opts)
        return _engine(S)

    off, on = lv(None), lv(ON)
    assert (on["cluster_partner"] == "").all()
    pd.testing.assert_frame_equal(off, on.drop(columns="cluster_partner"))
    assert not CPT.in_scope(_prepared(rows, ctx=ctx, gate=None, pol="negative", opts=ON), "[M+NO3]-")


def test_the_scope_is_the_urea_profile_s_cluster_adduct_only():
    S = _pair(opts=ON)
    assert CPT.in_scope(S, CLU) and not CPT.in_scope(S, PROT) and not CPT.in_scope(S, "[M+NH4]+")
    assert not CPT.in_scope(_pair(), CLU)          # option off


# --------------------------------------------------------------------------- off == base
def test_off_is_the_scale_before_the_rule_on_synthetic_runs():
    for kw in (dict(), dict(r=0.5), dict(n=MCL, cl_kw=_cl(), pr_kw=_cl())):
        base = _decide(_pair(**kw))
        off = _engine(_pair(opts={"cluster_partner": "off"}, **kw))
        assert "cluster_partner" not in base.columns and "cluster_partner" not in off.columns
        assert base.to_csv(index=False) == off.to_csv(index=False)
        assert LL.decide(_pair(**kw)).to_csv(index=False) == \
            LL.decide(_pair(opts={"cluster_partner": "off"}, **kw)).to_csv(index=False)


def test_on_moves_only_the_settled_cluster_row():
    off = _engine(_pair())
    on = _engine(_pair(opts=ON))
    a, b = off.set_index(["neutral_formula", "adduct"]), on.set_index(["neutral_formula", "adduct"])
    assert a.loc[(M, PROT)].to_dict() == b.loc[(M, PROT)].drop("cluster_partner").to_dict()
    assert a.loc[(M, CLU), "evidence_level"] == "4c" and b.loc[(M, CLU), "evidence_level"] == "4a"


# --------------------------------------------------------------------------- the script restates the rule
COMPARED = ("evidence_level", "claim", "would_lift", "competitors_left", "split_pinned", "inpass_level", "inpass_why")


@pytest.mark.parametrize("kw", [dict(), dict(r=0.5), dict(npts=20), dict(gate=_Gate(keep={"C9H11NO3"})),
                                dict(n=MCL, cl_kw=_cl(), pr_kw=_cl()),
                                dict(cl_kw=dict(committed_matched="", committed_matched_lines="",
                                                committed_tested_lines="13C"))])
def test_the_script_decides_every_case_like_the_engine(kw):
    core = _engine(_pair(opts=ON, **kw)).set_index(["neutral_formula", "adduct"])
    mine = LL.decide(_pair(opts=ON, **kw)).set_index(["neutral_formula", "adduct"])
    assert list(core.index) == list(mine.index)
    for col in COMPARED:
        assert core[col].tolist() == mine[col].tolist(), col
    assert core["split_how"].tolist() == mine["split_text"].tolist()
    assert core["cluster_partner"].tolist() == mine["cluster_partner"].tolist()


# --------------------------------------------------------------------------- the level fixtures, off == base
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "levels"


@pytest.fixture(scope="module")
def fixture_dirs(tmp_path_factory):
    from tests.test_levels_fixtures import SETS, materialize
    base = tmp_path_factory.mktemp("cp_fixtures")
    return {s: materialize(s, base) for s in SETS}


def test_off_levels_the_fixture_runs_byte_for_byte_as_the_default(fixture_dirs):
    from peaky.assignment import evidence as EV
    for name, rd in fixture_dirs.items():
        base = EV.level_source(EV.source_from_run_dir(str(rd)))
        src = EV.source_from_run_dir(str(rd))
        src.level_options = {"cluster_partner": "off"}
        off = EV.level_source(src)
        assert "cluster_partner" not in off.columns
        assert SC.for_output(base).to_csv(index=False) == SC.for_output(off).to_csv(index=False), name
        a = LL.decide_source(EV.source_from_run_dir(str(rd)))
        src = EV.source_from_run_dir(str(rd))
        src.level_options = {"cluster_partner": "off"}
        assert a.to_csv(index=False) == LL.decide_source(src).to_csv(index=False), name


def test_on_writes_the_column_on_every_cluster_row_of_the_uronium_fixture(fixture_dirs):
    from peaky.assignment import evidence as EV
    src = EV.source_from_run_dir(str(fixture_dirs["v1_uronium"]))
    src.level_options = dict(ON)
    on = EV.level_source(src)
    base = EV.level_source(EV.source_from_run_dir(str(fixture_dirs["v1_uronium"])))
    clu = on["adduct"] == CLU
    assert clu.any() and (on.loc[clu, "cluster_partner"] != "").all()
    assert (on.loc[~clu, "cluster_partner"] == "").all()
    # only cluster rows can move
    moved = on["evidence_level"].to_numpy() != base["evidence_level"].to_numpy()
    assert not (moved & ~clu.to_numpy()).any()
    assert on.loc[clu, "cluster_partner"].str.match(r"(settled: |not settled \(|not reached \()").all()
    settled = on["cluster_partner"].str.startswith("settled")
    assert (on.loc[settled, "split_pinned"].astype(bool)).all()
    # the settle is an overlay: every row it did not settle equals the rule-off record in every column
    a, b = SC.for_output(base), SC.for_output(on.drop(columns="cluster_partner"))
    keep = ~settled.to_numpy()
    assert list(a.columns) == list(b.columns)
    assert a[keep].to_csv(index=False) == b[keep].to_csv(index=False)


# --------------------------------------------------------------------------- the pair's correlation counts once
#: the route fact of the cluster and its [M+H]+ partner, as the cluster row's record carries it
PAIR_FACT = (f"two routes co-vary beyond the run's common trend: {CLU} + {PROT} r 0.99 over 40 spectra "
             "(run bar r >= 0.90 beyond the common trend, calibrated [M+H]+ -> [M+(CH4N2O)H]+, the lower of both ways)")
OTHER_FACT = (f"two routes co-vary beyond the run's common trend: {CLU} + [M+NH4]+ r 0.97 over 40 spectra "
              "(run bar r >= 0.90 beyond the common trend, calibrated [M+NH4]+ -> [M+(CH4N2O)H]+, the lower of both ways)")
NO_LINE = dict(committed_matched="", committed_matched_lines="", committed_tested_lines="")


def test_the_pair_route_fact_split_keeps_other_partners():
    f = CPT.pair_route_fact
    assert f("", CLU) == ("", "")
    assert f(PAIR_FACT, CLU) == ("", PAIR_FACT)
    assert f(OTHER_FACT, CLU) == (OTHER_FACT, "")
    assert f(f"{OTHER_FACT}; {PAIR_FACT}", CLU) == (OTHER_FACT, PAIR_FACT)
    rev = f"two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99 over 40 spectra"
    assert f(rev, CLU) == ("", rev)
    assert CPT.settled("settled: partner") and not CPT.settled("not settled (x): partner")


def test_a_settled_cluster_with_only_its_pair_route_fact_is_4b():
    S = _pair(cl_kw=dict(NO_LINE, route_fact=PAIR_FACT), opts=ON)
    c = _get(_engine(S), M, CLU)
    assert c.split_pinned and c.cluster_partner.startswith("settled")
    assert c.evidence_level == "4b"
    assert PAIR_FACT not in c.positive_fact
    assert CPT.ROUTE_NOT_COUNTED + PAIR_FACT in c.tags
    assert CPT.ROUTE_NOT_COUNTED_KIND in c.tag_kinds.split("|")
    assert c.cluster_partner.endswith(CPT.ROUTE_NOT_COUNTED_NOTE)
    # no own line was testable: the record says so; the pair's own route fact is offered as no way up
    assert CPT.NO_OWN_LINE_NOTE in c.cluster_partner
    assert CPT.LIFT_PAIR_ROUTE_NOTE in c.would_lift


@pytest.mark.parametrize("n,kw", [(M, {}), (MCL, _cl())])
def test_a_settled_cluster_with_its_own_in_band_line_is_4a(n, kw):
    """An own in-band 13C (CHO neutral) or 37Cl (Cl neutral) line is a fact of its own: 4a."""
    pr = _cl() if n == MCL else {}
    c = _get(_engine(_pair(n, cl_kw=dict(kw, route_fact=PAIR_FACT), pr_kw=pr, opts=ON)), n, CLU)
    assert c.split_pinned and c.cluster_partner.startswith("settled")
    assert c.evidence_level == "4a"
    assert "own in-band isotope line" in c.positive_fact and PAIR_FACT not in c.positive_fact
    assert CPT.ROUTE_NOT_COUNTED + PAIR_FACT in c.tags


def test_a_route_fact_through_another_partner_still_counts():
    c = _get(_engine(_pair(cl_kw=dict(NO_LINE, route_fact=f"{OTHER_FACT}; {PAIR_FACT}"), opts=ON)), M, CLU)
    assert c.split_pinned and c.evidence_level == "4a"
    assert OTHER_FACT in c.positive_fact and PAIR_FACT not in c.positive_fact
    assert CPT.ROUTE_NOT_COUNTED + PAIR_FACT in c.tags and CPT.ROUTE_NOT_COUNTED + OTHER_FACT not in c.tags


def test_a_route_fact_on_a_row_the_rule_did_not_settle_is_unchanged():
    """Rule off, or on but not settled (low r): the route fact counts as before, no tag."""
    for opts, r in (({"cluster_partner": "off"}, 0.99), (ON, 0.5)):
        S = _pair(r=r, cl_kw=dict(NO_LINE, route_fact=PAIR_FACT), opts=opts)
        c = _get(_engine(S), M, CLU)
        assert not c.split_pinned and c.evidence_level == "4c"
        assert PAIR_FACT in c.positive_fact and CPT.ROUTE_NOT_COUNTED not in c.tags
    base = _decide(_pair(cl_kw=dict(NO_LINE, route_fact=PAIR_FACT)))
    off = _engine(_pair(cl_kw=dict(NO_LINE, route_fact=PAIR_FACT), opts={"cluster_partner": "off"}))
    assert base.to_csv(index=False) == off.to_csv(index=False)


@pytest.mark.parametrize("cl", [dict(NO_LINE, route_fact=PAIR_FACT), dict(route_fact=PAIR_FACT),
                                dict(NO_LINE, route_fact=f"{OTHER_FACT}; {PAIR_FACT}")])
def test_the_script_counts_the_pair_route_fact_like_the_engine(cl):
    core = _engine(_pair(cl_kw=cl, opts=ON)).set_index(["neutral_formula", "adduct"])
    mine = LL.decide(_pair(cl_kw=cl, opts=ON)).set_index(["neutral_formula", "adduct"])
    for col in COMPARED:
        assert core[col].tolist() == mine[col].tolist(), col
    assert core["cluster_partner"].tolist() == mine["cluster_partner"].tolist()
    # the engine prefixes each fact with its family word; the script writes the bare texts
    for t in (PAIR_FACT, OTHER_FACT):
        assert [t in x for x in core["positive_fact"]] == [t in x for x in mine["positive_fact"]]


# --------------------------------------------------------------------------- the pair's route fact on both rows
#: the pair's route fact as the engine writes it on the [M+H]+ row (positive_route_facts writes it on both rows)
PAIR_FACT_REV = (f"two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99 over 40 spectra "
                 "(run bar r >= 0.90 beyond the common trend, calibrated [M+H]+ -> [M+(CH4N2O)H]+, the lower of both "
                 "ways)")


def _both(cl=None, pr=None, **kw):
    return _pair(cl_kw={**(cl or {}), "route_fact": PAIR_FACT}, pr_kw={**(pr or {}), "route_fact": PAIR_FACT_REV},
                 **kw)


def _agree(make):
    """The engine's and the script's records of the same synthetic source agree (levels, split, the rule's cell)."""
    core = _engine(make()).set_index(["neutral_formula", "adduct"])
    mine = LL.decide(make()).set_index(["neutral_formula", "adduct"])
    for col in COMPARED:
        assert core[col].tolist() == mine[col].tolist(), col
    assert core["split_how"].tolist() == mine["split_text"].tolist()
    assert core["cluster_partner"].tolist() == mine["cluster_partner"].tolist()
    return core


def test_without_pair_routes_takes_only_this_pair_s_clause_off_the_partner_row():
    P = pd.DataFrame([_row(M, CLU, route_fact=PAIR_FACT), _row(M, PROT, route_fact=f"{PAIR_FACT_REV}; {OTHER_FACT}"),
                      _row("C7H6O", PROT, route_fact=PAIR_FACT_REV)])
    before = P.copy()
    Q = CPT.without_pair_routes(P, CLU)
    pd.testing.assert_frame_equal(P, before)                 # the input is not changed
    assert Q["route_fact"].tolist() == [PAIR_FACT, OTHER_FACT, PAIR_FACT_REV]   # no cluster row of C7H6O: kept
    Pn = P.drop(columns="route_fact")
    assert CPT.without_pair_routes(Pn, CLU) is Pn            # no route fact column: nothing to take off
    assert LL._cp_strip(P, CLU)["route_fact"].tolist() == Q["route_fact"].tolist()


def test_both_rows_partner_4a_by_its_own_line_settles_the_cluster_at_4a_by_its_own_line():
    rec = _agree(lambda: _both(opts=ON))
    c, p = rec.loc[(M, CLU)], rec.loc[(M, PROT)]
    assert p.evidence_level == "4a" and PAIR_FACT_REV in p.positive_fact
    assert c.split_pinned and c.cluster_partner.startswith(f"settled: partner {M} [M+H]+ at 4a;")
    assert c.evidence_level == "4a" and "own in-band isotope line" in c.positive_fact
    assert PAIR_FACT not in c.positive_fact and CPT.ROUTE_NOT_COUNTED + PAIR_FACT in c.tags
    assert c.cluster_partner.endswith(CPT.ROUTE_NOT_COUNTED_NOTE)


def test_both_rows_cluster_without_an_own_line_settles_at_4b():
    rec = _agree(lambda: _both(cl=NO_LINE, opts=ON))
    c = rec.loc[(M, CLU)]
    assert c.split_pinned and c.cluster_partner.startswith(f"settled: partner {M} [M+H]+ at 4a;")
    assert c.evidence_level == "4b" and PAIR_FACT not in c.positive_fact
    assert CPT.LIFT_PAIR_ROUTE_NOTE in c.would_lift


def test_both_rows_partner_4b_by_its_pin_alone_settles():
    """The partner has no own line: 4a only by this pair's route fact, 4b by its pin without it -- it qualifies."""
    rec = _agree(lambda: _both(cl=NO_LINE, pr=NO_LINE, opts=ON))
    c, p = rec.loc[(M, CLU)], rec.loc[(M, PROT)]
    assert p.evidence_level == "4a"
    assert c.split_pinned and c.cluster_partner.startswith(f"settled: partner {M} [M+H]+ at 4b;")
    assert c.evidence_level == "4b"


def test_both_rows_partner_below_4b_without_the_pair_does_not_settle():
    """A route fact pins no split: an ion-only partner stays 4c with or without this pair's route fact."""
    rec = _agree(lambda: _both(pr=dict(ion_only_reading=True), opts=ON))
    c = rec.loc[(M, CLU)]
    assert not c.split_pinned and c.evidence_level == "4c"
    assert c.cluster_partner.startswith("not settled (partner at 4c, not 4b or better without this pair)")
    assert PAIR_FACT in c.positive_fact          # not settled: the route fact counts as before


def test_a_partner_resting_on_this_pair_otherwise_does_not_settle():
    """A hand-built partner map: a rest that is not the route fact still refuses (engine and script)."""
    S = _pair(opts=ON)
    S.cluster_partners = {M: dict(level="4a", pinned=True, rests="its positive fact names this pair's ion")}
    c = _get(_decide(S), M, CLU)
    assert not c.split_pinned and "rests on this pair: its positive fact names this pair's ion" in c.cluster_partner


def test_a_partner_map_with_an_open_split_does_not_settle(monkeypatch):
    """The partner's pin is read on its own: a 4b with its split open (hand-built) is refused by engine and script."""
    S = _pair(opts=ON)
    S.cluster_partners = {M: dict(level="4b", pinned=False, rests="")}
    c = _get(_decide(S), M, CLU)
    assert not c.split_pinned and "partner at 4b, its split open, not 4b or better" in c.cluster_partner
    monkeypatch.setattr(LL, "cluster_partner_levels", lambda off, cl: {M: ("4b", False, "")})
    m = _get(LL.decide(_pair(opts=ON)), M, CLU)
    assert m.cluster_partner == c.cluster_partner and not m.split_pinned


# --------------------------------------------------------------------------- a veto on the cluster
@pytest.mark.parametrize("flag,note,who", [("iso_veto", "iso_note", "the batch isotope check"),
                                           ("label_veto", "label_note", "the label check")])
def test_a_vetoed_cluster_is_not_settled(flag, note, who):
    rec = _agree(lambda: _pair(cl_kw={flag: True, note: "a synthetic veto"}, opts=ON))
    c = rec.loc[(M, CLU)]
    assert not c.split_pinned
    assert c.cluster_partner.startswith(f"not settled ({who} vetoes the reading: a synthetic veto)")
    assert CPT.own_line_gap({flag: True}) == f"{who} vetoes the reading"


# --------------------------------------------------------------------------- which r, its print
def _trend_ts(npts, own: bool, seed=5):
    """A run whose spectra share one common trend over ten background ions; the pair follows that trend only
    (own=False: raw r high, common-trend-removed r low) or also a trend of its own (own=True: both high)."""
    rng = np.random.default_rng(seed)
    c = 2.0 * rng.normal(size=npts)
    s = rng.normal(size=npts) if own else np.zeros(npts)
    e = 0.1 if own else 0.3
    series = {(f"C{k}H{2 * k}O", PROT): list(np.exp(8 + c + 0.3 * rng.normal(size=npts))) for k in range(3, 13)}
    series[(M, CLU)] = list(np.exp(7 + c + s + e * rng.normal(size=npts)))
    series[(M, PROT)] = list(np.exp(7.5 + c + s + e * rng.normal(size=npts)))
    return _ts(series, 0)


def _trend_pair(own, **opts):
    return _prepared([_row(M, CLU), _row(M, PROT)], ts=_trend_ts(40, own), opts={**ON, **opts})


def test_the_common_trend_option_reads_the_r_the_route_facts_read():
    S = _trend_pair(False, cluster_partner_r="raw")
    r_raw, _n, _co, k = CPT.pair_record(S, M, CLU)
    assert k == "raw" and r_raw >= 0.9
    r_cm, n_cm, _co, k = CPT.pair_record(_trend_pair(False), M, CLU)       # the default r
    assert k == "cm" and n_cm == 40 and r_cm < 0.9
    raw = _agree(lambda: _trend_pair(False, cluster_partner_r="raw")).loc[(M, CLU)]
    assert raw.split_pinned and f"r {r_raw:.3f} (raw) over 40 points" in raw.cluster_partner
    cm = _agree(lambda: _trend_pair(False)).loc[(M, CLU)]
    assert not cm.split_pinned
    assert cm.cluster_partner.startswith(f"not settled (r {r_cm:.3f} below 0.9)")
    assert "(common trend removed) over 40 points" in cm.cluster_partner
    own = _agree(lambda: _trend_pair(True)).loc[(M, CLU)]
    assert own.split_pinned and "(common trend removed)" in own.split_how


def test_the_option_r_defaults_cm_and_is_normalised():
    """The default r is the one with the common trend removed: a pair that only shares the run's common trend
    (raw r high, cm r low) does not settle under the default; raw stays selectable."""
    assert NM.options(None)["cluster_partner_r"] == "cm" == CPT.DEFAULT_R
    assert NM.options({"cluster_partner_r": " RAW "})["cluster_partner_r"] == "raw"
    S = _trend_pair(False)
    assert CPT.pair_record(S, M, CLU)[3] == "cm"
    c = _agree(lambda: _trend_pair(False)).loc[(M, CLU)]
    assert not c.split_pinned and c.evidence_level == "4c" and c.cluster_partner.startswith("not settled (r 0.")
    assert _agree(lambda: _trend_pair(False, cluster_partner_r="raw")).loc[(M, CLU)].split_pinned


def test_the_docs_and_the_help_name_cm_as_the_default_r():
    import inspect

    from peaky import cli
    docs = (Path(__file__).resolve().parents[1] / "docs" / "EVIDENCE_LEVELS.md").read_text()
    assert "`cluster_partner_r=cm`" in docs and "`cluster_partner_r=raw`" not in docs.split("LEVEL_OPTIONS_DEFAULT")[-1]
    assert "cluster_partner_r=cm|raw (default cm" in inspect.getsource(cli._add_universe_flags)


@pytest.mark.parametrize("key,val", [("cluster_partner_r", "pearson"), ("cluster_partner_min_r", "2"),
                                     ("cluster_partner_min_points", "1"), ("cluster_partner", "maybe")])
def test_a_names_only_relevel_refuses_a_bad_value(tmp_path, key, val):
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError, match=key):
        CF.rename_run(str(tmp_path / "run"), out_dir=str(tmp_path / "out"), level_options={key: val})


def test_r_prints_at_three_decimals_so_a_miss_never_reads_as_the_bar():
    S = _pair(r=0.9, npts=40, opts=ON)
    r, _n, _co, _k = CPT.pair_record(S, M, CLU)
    bar = f"{r + 0.0004:.4f}"            # just above r: at 2 decimals both would print alike
    rec = _agree(lambda: _pair(r=0.9, npts=40, opts={**ON, "cluster_partner_min_r": bar}))
    shown = CPT.r_shown(r, float(bar))
    assert float(shown) < float(bar) and len(shown.split(".")[1]) >= 3
    assert rec.loc[(M, CLU)].cluster_partner.startswith(f"not settled (r {shown} below {float(bar)!r})")


def test_one_co_file_reads_singular():
    c = _agree(lambda: _pair(opts=ON)).loc[(M, CLU)]
    assert c.cluster_partner.split("; ")[2] == "1 co-file"
    c = _agree(lambda: _pair(opts=ON, nfiles=3)).loc[(M, CLU)]
    assert "; 3 co-files" in c.cluster_partner


def test_a_split_decided_before_the_rule_reads_not_reached():
    S = _pair(opts=ON)
    CPT.attach(S, lambda: _decide(S))
    t = CPT.not_reached(S, M, CLU, True, "only decomposition [a note]")
    assert t.startswith("not reached (the split is pinned before the rule: only decomposition): partner ")


# --------------------------------------------------------------------------- the rests test on a token boundary
def _rests_both(n, *, positive_fact="", split_text=""):
    """The engine's and the script's rests test on one partner row (no series exclusion, no MS2 precedence)."""
    core = CPT.rests_on_pair(neutral=n, inpass_level="4a", inpass_why="x", n_series_excl=0, split_text=split_text,
                             positive_fact=positive_fact, cluster_anchor=False)
    mine = LL._cp_rests(dict(inpass_level="4a", inpass_why="x", n_series_excl=0, positive_fact=positive_fact,
                             split_text=split_text), n, CLU, False)
    return core, mine


def test_a_formula_that_ends_in_the_neutral_is_not_this_pair_s_ion():
    """H2O2 is a textual suffix of CH2O2: CH2O2's urea-cluster ion is no rest of H2O2's partner (both sides)."""
    other = f"split: same neutral through the other reagent CH2O2 {CLU}"
    assert _rests_both("H2O2", positive_fact=other) == ("", "")
    assert _rests_both("H2O2", split_text=f"only decomposition; CH2O2 {CLU} not plausible") == ("", "")
    own = f"split: same neutral through the other reagent H2O2 {CLU}"
    for t in _rests_both("H2O2", positive_fact=own):
        assert t == f"its positive fact names this pair's ion H2O2 {CLU}"
    for t in _rests_both("H2O2", split_text=f"H2O2 {CLU}; 2 decompositions"):
        assert t.startswith("its split names this pair's ion")
    clause = f"two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99"
    for t in _rests_both("H2O2", positive_fact=f"split: {clause}"):
        assert "route clause" in t
    assert CPT.names_token(f"a; {M} {CLU}", f"{M} {CLU}") and not CPT.names_token(f"X{M} {CLU}", f"{M} {CLU}")


@pytest.mark.parametrize("other", [True, False])
def test_engine_and_script_read_a_cross_fact_naming_a_cluster_ion_alike(other):
    """End to end: a partner whose cross fact names ANOTHER neutral's urea-cluster ion still settles the cluster;
    one naming this pair's own cluster ion refuses it. Engine and script agree on both."""
    who = "C7H6O" if other else M
    fact = f"same neutral through the other reagent {who} {CLU}"
    rec = _agree(lambda: _pair(pr_kw=dict(tof_cross_fact=fact), opts=ON))
    c = rec.loc[(M, CLU)]
    if other:
        assert c.split_pinned and c.cluster_partner.startswith(f"settled: partner {M} [M+H]+ at 4a;")
    else:
        assert not c.split_pinned
        assert c.cluster_partner.startswith(
            f"not settled (the partner's level rests on this pair: its positive fact names this pair's ion {M} {CLU})")


# --------------------------------------------------------------------------- cm over too few ions
def test_cm_over_too_few_ions_reads_n_a_and_does_not_settle():
    """With the two route ions alone the common trend is their own mean (r = -1 for any pair): r is n/a, the row
    does not settle and the cell says why; engine and script agree. Raw on the same series settles."""
    few = _agree(lambda: _pair(flat=0, opts={**ON, "cluster_partner_r": "cm"})).loc[(M, CLU)]
    assert not few.split_pinned
    txt_ = CPT.few_text(2)
    assert txt_ == f"n/a (too few ions for the common trend: 2, fewer than {CPT.CM_MIN_IONS})"
    assert few.cluster_partner.startswith(f"not settled (r {txt_}): ")
    assert f"r {txt_} (common trend removed) over 40 points" in few.cluster_partner
    assert "-1.000" not in few.cluster_partner
    r, n, _co, k = CPT.pair_record(_pair(flat=0, opts={**ON, "cluster_partner_r": "cm"}), M, CLU)
    assert k == "cm" and n == 40 and not np.isfinite(r)
    assert _agree(lambda: _pair(flat=0, opts={**ON, "cluster_partner_r": "raw"})).loc[(M, CLU)].split_pinned
    # twelve ions (the common-trend test's run) are enough: r is read
    assert CPT.cm_ions(_trend_pair(True, cluster_partner_r="cm")) == 12 >= CPT.CM_MIN_IONS


# --------------------------------------------------------------------------- the 5a ceiling, a later MS2 pin
def test_a_cluster_the_confidence_ceiling_holds_is_not_settled():
    """The engine-confidence ceiling is a hold of its own: the cluster is not settled and says so."""
    rec = _agree(lambda: _pair(cl_kw=dict(lowconf=True), opts=ON))
    c = rec.loc[(M, CLU)]
    assert not c.split_pinned and c.evidence_level == "5a"
    assert c.cluster_partner.startswith(f"not settled (held by {c.inpass_why}): partner {M} [M+H]+ at 4a;")


def test_a_cluster_the_rule_refused_but_the_ms2_release_pins_says_so():
    from peaky.assignment.levels import ms2 as MS
    from peaky.ms2 import levelfacts as LF
    ion = "C9H15N2O3+"
    assert MS._ion_key(ion) == MS._pair_key(M, CLU)
    rec0 = _engine(_pair(r=0.5, opts=ON))
    c0 = _get(rec0, M, CLU)
    assert not c0.split_pinned and c0.cluster_partner.startswith("not settled (r ")
    fact = dict(parent_mz=C.ion_mz(M, CLU), ion=ion, ion_mz=C.ion_mz(M, CLU), adduct=CLU, role="target",
                ion_established=False, beaten_rivals="", ion_how="", release=True, release_share=0.8,
                release_how="reagent release 80 % of its own products", loss="", loss_text="", loss_products="",
                loss_how="")
    rec1 = MS.apply(rec0, pd.DataFrame([fact], columns=list(LF.LEVEL_FACT_COLUMNS)))
    out = CPT.after_ms2(rec0, rec1)
    c = _get(out, M, CLU)
    assert c.split_pinned and c.cluster_partner == c0.cluster_partner + CPT.MS2_LATER
    assert _get(out, M, PROT).cluster_partner == _get(rec0, M, PROT).cluster_partner
    assert CPT.after_ms2(out, out) is out                     # nothing newly pinned: unchanged


# --------------------------------------------------------------------------- the settle is an overlay
def _exact(npts, r, seed=7):
    """Two log-height series whose sample correlation is r to float precision."""
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=npts), rng.normal(size=npts)
    x, z = x - x.mean(), z - z.mean()
    z = z - (z @ x) / (x @ x) * x
    z = z * np.sqrt((x @ x) / (z @ z))
    y = r * x + np.sqrt(max(0.0, 1 - r * r)) * z
    return list(np.exp(8 + x)), list(np.exp(7 + y))


A1, A2, A3, B0, G0 = "C8H10O2", "C9H12O2", "C10H14O2", "C7H8O2", "C11H16O2"
PAIR_R = f"two routes co-vary beyond the run's common trend: {PROT} + {CLU} r 0.99 over 40 spectra"


def _mixed(opts):
    """A source of several CH2-related clusters and [M+H]+ rows, one with a low r, one with the pair's route fact
    on both rows, an NH4 row and three plain [M+H]+ rows."""
    s = {}
    for k, nn in enumerate((A1, A2, A3, G0)):
        s[(nn, CLU)], s[(nn, PROT)] = _exact(40, 0.99, seed=20 + k)
    s[(B0, CLU)], s[(B0, PROT)] = _exact(40, 0.5, seed=30)
    for k, nn in enumerate(("C6H6O", "C10H16", "C5H8O2")):
        s[(nn, PROT)] = _exact(40, 0.3, seed=40 + k)[0]
    rows = [_row(A1, CLU), _row(A1, PROT), _row(A2, CLU), _row(A2, PROT), _row(A3, CLU), _row(A3, PROT),
            _row(B0, CLU), _row(B0, PROT), _row("C6H6O", PROT), _row("C10H16", PROT), _row("C5H8O2", PROT),
            _row("C5H8O2", "[M+NH4]+"), _row(G0, CLU, route_fact=PAIR_FACT, **NO_LINE),
            _row(G0, PROT, route_fact=PAIR_R)]
    return _prepared(rows, ts=_ts(s), opts=opts, nfiles=3)


def _chain(opts):
    """Two clusters with other-source partners whose [M+H]+ rows sit in one file (no own two-routes co-files), and a
    CH2 neighbour cluster with a competitor left: settling the two must not anchor a series exclusion on it."""
    rows = [_row(A1, CLU), _row(A1, PROT), _row(A2, CLU), _row(A2, PROT), _row(A3, CLU)]
    s = {}
    for k, nn in enumerate((A1, A2)):
        s[(nn, CLU)], s[(nn, PROT)] = _exact(40, 0.99, seed=50 + k)
    s[(A3, CLU)] = _exact(40, 0.99, seed=60)[0]
    S = _prepared(rows, ts=_ts(s), opts=opts, nfiles=3)
    P = S.P
    S.pf = {f: pd.DataFrame(dict(role="M0", neutral_formula=k["neutral_formula"], adduct=k["adduct"], method="grid",
                                 height=1e5, mz=k["mz"]))
            for f, k in (("f1", P), ("f2", P[P["adduct"] != PROT]), ("f3", P[P["adduct"] != PROT]))}
    comp = dict(neutral_formula=A3, adduct=CLU, competitor=f"C11H10O {CLU}", kind="alt", ppm=0.4, status="left",
                how="", why="", window="", comp_neutral="C11H10O", comp_adduct=CLU, ion_score=0.9,
                ion_score_file="f1", ppm_file="f1")
    S.comps = pd.DataFrame([comp], columns=list(CP.COMP_COLUMNS))
    return S


OTHER_PARTNERS = {A1: {"deprotonation": ["other A1 [M-H]- two routes"]},
                  A2: {"deprotonation": ["other A2 [M-H]- two routes"]}}


def _engine_p(S, partners):
    def dec():
        res = DC.inpass(S, partners)
        rec = DC.records(S, res, DC.inpass_texts(S, res), DC.relevel(S, res))
        rec["claim"] = rec["evidence_level"].map(SC.claim_class)
        return rec
    CPT.attach(S, dec)
    return dec()


def _only_settled_rows_move(off, on):
    """Every row the rule did not settle equals the rule-off record in every column; the settled rows are returned."""
    a, b = off.set_index(["neutral_formula", "adduct"]), on.set_index(["neutral_formula", "adduct"])
    settled = [k for k in b.index if CPT.settled(b.loc[k, "cluster_partner"])]
    for k in b.index:
        if k in settled:
            continue
        diff = [c for c in a.columns if str(a.loc[k, c]) != str(b.loc[k, c])]
        assert not diff, (k, diff)
    return settled


def test_settling_two_clusters_with_other_source_partners_moves_no_other_row():
    """A1 and A2 clusters settle; their CH2 neighbour A3 (a competitor left, no partner row)
    stays at 5a with its competitor, no series exclusion and no anchor from the settled rows; engine == script."""
    off = _engine_p(_chain(None), OTHER_PARTNERS)
    on = _engine_p(_chain(dict(ON)), OTHER_PARTNERS)
    settled = _only_settled_rows_move(off, on)
    assert set(settled) == {(A1, CLU), (A2, CLU)}
    c = _get(on, A3, CLU)
    assert c.evidence_level == "5a" and c.n_series_excl == 0 and c.competitors_left == f"C11H10O {CLU}"
    for nn in (A1, A2):
        s = _get(on, nn, CLU)
        assert s.split_pinned and s.anchor_kind == _get(off, nn, CLU).anchor_kind == "none"
        assert s.inpass_level in ("4a", "4b")
    mine = LL.decide(_chain(dict(ON)), OTHER_PARTNERS).set_index(["neutral_formula", "adduct"])
    core = on.set_index(["neutral_formula", "adduct"])
    for col in COMPARED:
        assert core[col].tolist() == mine[col].tolist(), col
    assert core["cluster_partner"].tolist() == mine["cluster_partner"].tolist()


def test_on_a_mixed_source_only_settled_rows_move():
    off, on = _engine(_mixed(None)), _engine(_mixed(dict(ON)))
    settled = _only_settled_rows_move(off, on)
    assert {(A1, CLU), (A2, CLU), (A3, CLU), (G0, CLU)} <= set(settled)
    assert (B0, CLU) not in settled
    core = on.set_index(["neutral_formula", "adduct"])
    mine = LL.decide(_mixed(dict(ON))).set_index(["neutral_formula", "adduct"])
    for col in COMPARED:
        assert core[col].tolist() == mine[col].tolist(), col
    assert core["cluster_partner"].tolist() == mine["cluster_partner"].tolist()


# --------------------------------------------------------------------------- held by another rejection
def _comp_left(S):
    c = dict(neutral_formula=M, adduct=CLU, competitor=f"C11H10O {CLU}", kind="alt", ppm=0.4, status="left", how="",
             why="", window="", comp_neutral="C11H10O", comp_adduct=CLU, ion_score=0.9, ion_score_file="f1",
             ppm_file="f1")
    S.comps = pd.DataFrame([c], columns=list(CP.COMP_COLUMNS))
    return S


@pytest.mark.parametrize("case,level", [("below", "5b"), ("no_comp_info", "5b"), ("competitor", "5a"),
                                        ("ion_only", "4c"), ("lowconf", "5a")])
def test_a_cluster_held_by_another_rejection_is_not_settled(case, level):
    """Settled only when the open split is the row's only hold: a Candidate-level (below) or untestable row (5b), a
    competitor left or the ceiling (5a), an ion-only reading (4c) keep their rule-off record and say what holds them."""
    kw = {"below": dict(below=True), "no_comp_info": dict(no_comp_info=True), "ion_only": dict(ion_only_reading=True),
          "lowconf": dict(lowconf=True), "competitor": {}}[case]

    def make(opts):
        S = _pair(cl_kw=kw, opts=opts)
        return _comp_left(S) if case == "competitor" else S

    off, on = _engine(make(None)), _engine(make(dict(ON)))
    c, o = _get(on, M, CLU), _get(off, M, CLU)
    assert c.evidence_level == o.evidence_level == level and not c.split_pinned
    assert c.cluster_partner.startswith(f"not settled (held by {o.inpass_why}): partner {M} [M+H]+ at ")
    assert _only_settled_rows_move(off, on) == []
    _agree(lambda: make(dict(ON)))


# --------------------------------------------------------------------------- the printed r and the bar
@pytest.mark.parametrize("r,bar,shown", [(0.8996, 0.9, "0.8996"), (0.89999, 0.9, "0.89999"), (0.8994, 0.9, "0.899"),
                                         (0.9, 0.9, "0.900"), (0.90049, 0.9005, "0.900"), (0.9005, 0.9005, "0.9005"),
                                         (0.99, 0.9, "0.990"), (float("nan"), 0.9, "n/a")])
def test_the_printed_r_never_contradicts_the_bar(r, bar, shown):
    s = CPT.r_shown(r, bar)
    if np.isfinite(r):
        assert (float(s) >= bar) == (r >= bar)
    assert s == shown and LL._cp_rfmt(r, bar) == s


def test_an_r_just_below_the_bar_prints_below_it():
    """r in [0.8995, 0.9) against 0.9: the cell never reads 'r 0.900 below 0.9' (engine and script)."""
    def make(opts):
        hc, hp = _exact(40, 0.8997)
        return _prepared([_row(M, CLU), _row(M, PROT)], ts=_ts({(M, CLU): hc, (M, PROT): hp}), opts=opts)
    r = CPT.pair_record(make(dict(ON)), M, CLU)[0]
    assert 0.8995 <= r < 0.9
    c = _agree(lambda: make(dict(ON))).loc[(M, CLU)]
    assert not c.split_pinned and "r 0.900 " not in c.cluster_partner
    assert c.cluster_partner.startswith(f"not settled (r {CPT.r_shown(r, 0.9)} below 0.9): ")


def test_an_r_exactly_at_the_bar_settles():
    """r >= min_r: the bar itself is met (engine and script)."""
    r = CPT.pair_record(_pair(opts=ON), M, CLU)[0]
    o = {**ON, "cluster_partner_min_r": repr(float(r))}
    c = _agree(lambda: _pair(opts=o)).loc[(M, CLU)]
    assert c.split_pinned and c.cluster_partner.startswith("settled: ")
    o = {**ON, "cluster_partner_min_r": repr(float(np.nextafter(r, 2.0)))}
    assert not _agree(lambda: _pair(opts=o)).loc[(M, CLU)].split_pinned


# --------------------------------------------------------------------------- the covalent reading's own evidence
COV = "C9H14N2O3"          # M + CH4N2O: the covalent reading of M's urea cluster


def test_a_covalent_reading_committed_as_its_own_row_is_not_settled():
    c = _agree(lambda: _pair(extra=[_row(COV, PROT)], opts=ON)).loc[(M, CLU)]
    assert not c.split_pinned
    assert c.cluster_partner.startswith(f"not settled (the covalent reading {COV} {PROT} has a committed row of its own)")


@pytest.mark.parametrize("r_y,settles", [(0.99, False), (0.2, True)])
def test_a_covalent_reading_with_a_correlated_partner_of_its_own_is_not_settled(r_y, settles):
    """A committed row of the covalent molecule on another adduct whose series follows the cluster ion: evidence on
    both sides, the split stays open; an uncorrelated one is no evidence."""
    def make(opts):
        hc, hp = _exact(40, 0.99)
        hy = _exact(40, r_y, seed=7)[1] if r_y < 0.9 else [h * 0.5 for h in hc]
        rows = [_row(M, CLU), _row(M, PROT), _row(COV, CLU)]
        return _prepared(rows, ts=_ts({(M, CLU): hc, (M, PROT): hp, (COV, CLU): hy}), opts=opts)
    c = _agree(lambda: make(dict(ON))).loc[(M, CLU)]
    assert bool(c.split_pinned) is settles
    if not settles:
        assert c.cluster_partner.startswith(
            f"not settled (the covalent reading {COV} has a correlated partner of its own: {COV} {CLU}, r ")


# --------------------------------------------------------------------------- the scope says why
def test_a_tof_run_is_out_of_scope_and_says_so():
    def make(opts):
        S = _pair(opts=opts)
        S.ctx.tof_axis = object()
        return S
    off, on = _engine(make(None)), _engine(make(dict(ON)))
    c = _get(on, M, CLU)
    assert not c.split_pinned and c.cluster_partner == CPT.OUT_TOF and _get(on, M, PROT).cluster_partner == ""
    pd.testing.assert_frame_equal(off, on.drop(columns="cluster_partner"))
    assert LL.decide(make(dict(ON)))["cluster_partner"].tolist() == on["cluster_partner"].tolist()


def test_a_composite_urea_profile_is_out_of_scope_and_says_so():
    class _Prof:
        name = "Ur+NH4_14N"

    def make(opts):
        S = _pair(opts=opts)
        S.ctx.space.prof = _Prof()
        return S
    off, on = _engine(make(None)), _engine(make(dict(ON)))
    c = _get(on, M, CLU)
    assert not c.split_pinned and c.cluster_partner == CPT.OUT_PROFILE.format(p="Ur+NH4_14N")
    pd.testing.assert_frame_equal(off, on.drop(columns="cluster_partner"))
    assert LL.decide(make(dict(ON)))["cluster_partner"].tolist() == on["cluster_partner"].tolist()


# --------------------------------------------------------------------------- a names-only relevel keeps the options
@pytest.mark.parametrize("given", [{"cluster_partner": "off"}, {"cluster_partner_min_r": "0.8"},
                                   {"cluster_partner_r": "raw"}])
def test_a_names_only_relevel_refuses_to_change_a_recorded_partner_option(tmp_path, given):
    import json

    from peaky.assignment import calfile as CF
    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_summary.json").write_text(json.dumps({"level_options": {"cluster_partner": "on"}}))
    with pytest.raises(CF.CalibrationError, match="cannot change " + next(iter(given))):
        CF.rename_run(str(run), out_dir=str(tmp_path / "out"), level_options=given)


def test_a_names_only_relevel_reads_a_recorded_retired_option_as_dropped(tmp_path):
    """A run that still records the retired cluster_split is read as the one table reads it (the retired key
    dropped), so the partner options it recorded are compared, not refused as a whole."""
    import json

    from peaky.assignment import calfile as CF
    run = tmp_path / "run"
    run.mkdir()
    (run / "batch_summary.json").write_text(json.dumps({"level_options": {"cluster_partner": "on",
                                                                           "cluster_split": "open"}}))
    with pytest.raises(CF.CalibrationError, match="cannot change cluster_partner_r"):
        CF.rename_run(str(run), out_dir=str(tmp_path / "out"), level_options={"cluster_partner_r": "raw"})


# --------------------------------------------------------------------------- the MS2 step through source.level_source
def test_a_cluster_the_rule_refused_and_the_ms2_release_pins_says_so_through_level_source(monkeypatch):
    """The after-MS2 call as a run makes it: source.level_source (its preparation replaced by the synthetic prepared
    set) levels a source whose level facts carry an MS2 reagent release of the urea cluster the rule refused (r
    below the bar): the release pins the split and the cell gains '[pinned later by the MS2 release]'; the partner's
    cell and the rule-off record are otherwise as levelled."""
    import types

    from peaky.assignment.levels import source as SRC
    from peaky.ms2 import levelfacts as LF
    fact = dict(parent_mz=C.ion_mz(M, CLU), ion="C9H15N2O3+", ion_mz=C.ion_mz(M, CLU), adduct=CLU, role="target",
                ion_established=False, beaten_rivals="", ion_how="", release=True, release_share=0.8,
                release_how="reagent release 80 % of its own products", loss="", loss_text="", loss_products="",
                loss_how="")
    facts = pd.DataFrame([fact], columns=list(LF.LEVEL_FACT_COLUMNS))

    def via_source(ms2):
        S = _pair(r=0.5, opts=ON)
        monkeypatch.setattr(SRC, "prepared", lambda src: S)
        monkeypatch.setattr(SRC, "committed_pairs", lambda pf: True)
        monkeypatch.setattr(SRC, "no_run_window", lambda src: False)
        monkeypatch.setattr(SRC.AX, "level_columns", lambda src, S_, out: out)
        src = types.SimpleNamespace(inputs=types.SimpleNamespace(ms2_facts=ms2), one_file_minima=False,
                                    instrument=lambda: ("orbitrap", None), per_file={})
        return SRC.level_source(src)

    before = via_source(None)
    c0 = _get(before, M, CLU)
    assert not c0.split_pinned and c0.cluster_partner.startswith("not settled (r ")
    out = via_source(facts)
    c = _get(out, M, CLU)
    assert c.split_pinned and c.cluster_partner == c0.cluster_partner + CPT.MS2_LATER
    assert _get(out, M, PROT).cluster_partner == _get(before, M, PROT).cluster_partner
    # without the after-MS2 call the cell would read as before: the call is what writes the note
    monkeypatch.setattr(CPT, "after_ms2", lambda b, r: r)
    assert _get(via_source(facts), M, CLU).cluster_partner == c0.cluster_partner
