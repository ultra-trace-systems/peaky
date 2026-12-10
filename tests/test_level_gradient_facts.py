"""The level gradient's fact rules, each checked against reference identifications before it was built:

  2a  rule C's batch 13C reading (tables/iso_checks.csv) is a 13C fact of a pinned Orbitrap pair -- only inside a
      strict tolerance (both readings within max(1, 10 %) of the count), never rule C's own wide 'agree' bar;
      support only (no competitor exclusion), one rung (levels.source.batch_c13_facts).
  4   (withdrawn: a sibling adduct's fact carried over a co-variation link cannot tell the same neutral from a
      chemical relative; 'other adduct' stays defined and unbuilt)
  5   on a positive Orbitrap run every route pair calibrates its own bar both ways and keeps the lower qualifying
      one; no fact for an N neutral or a shared route ion; the fact pins nothing (levels.source.positive_route_facts).

Synthetic, offline.
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import scale as SC
from peaky.assignment.levels import source as SRC
from peaky.chem import chemistry as CH
from tests.universe_fixtures import uv_named, with_universe  # noqa: E402
from tests.test_levels_tof import ORBI, TOF, _summary
from tests.test_levels_tof_facts import ACIDS, ROUTES, _level, _ts


# --------------------------------------------------------------------------- 2a: rule C's batch 13C reading
def _rule_c(rows):
    """A rule-C table: rows = [(neutral, adduct, verdict, n_used, n_carbon, c_area, c_height)]."""
    out = []
    for n, a, v, nu, nc, ca, ch in rows:
        out.append(dict(neutral_formula=n, adduct=a, check="C", instrument="orbitrap", ion="", mz=150.0,
                        stamped=True, n_spectra=60, n_used=nu, verdict=v, veto=v == "contradict", n_carbon=nc,
                        c_area=ca, c_height=ch, se_area=0.1, se_height=0.1, bias_area=0.0, bias_height=0.0,
                        occupied=0.0, note=""))
    return pd.DataFrame(out)


def _level_c(rows, iso, summary=None, height=2e3):
    """Orbitrap pairs at 2x the file gate (no own 13C line), no route bar (flat traces), with a rule-C table."""
    from peaky.assignment import evidence as EV
    from tests.test_levels_tof_facts import _ledger
    s = summary or _summary(ORBI)
    src = EV.source_from_frames({"f1": _ledger(rows, None, 0.0, height)},
                                run_inputs=SRC.RunInputs(summary=s, ts=_ts(ACIDS, own_signal=False), iso_checks=iso),
                                mode="adapted")
    return EV.level_source(src).set_index(["neutral_formula", "adduct"])


PAIRS = [(n, a) for n in ACIDS for a in ROUTES]


def test_the_batch_13c_reading_is_a_fact_only_inside_the_strict_tolerance():
    r = dict(check="C", verdict="agree", n_used=12, n_carbon=5, c_area=5.6, c_height=4.3, ion="C5H7O4-")
    assert SRC.batch_c13_text(r) == "13C (batch rule C, 12 spectra at predicted S/N >= 10)"
    # rule C 'agrees' out to max(1.5, 0.25 nC, 3 se); the fact needs both readings within max(1, 0.10 nC)
    assert SRC.batch_c13_text(dict(r, c_area=6.2)) == ""            # area 1.2 C off a 5 C count
    assert SRC.batch_c13_text(dict(r, c_height=3.9)) == ""          # height 1.1 C off
    assert SRC.batch_c13_text(dict(r, n_carbon=20, c_area=21.9, c_height=18.1)) != ""   # 10 % of 20 = 2 C
    assert SRC.batch_c13_text(dict(r, n_carbon=20, c_area=22.1, c_height=20)) == ""
    # only an 'agree' verdict over >= C_NMIN spectra whose +1 line 13C dominates
    for v in ("ambiguous", "contradict", "untestable", "scan_edge", "exempt_14N"):
        assert SRC.batch_c13_text(dict(r, verdict=v)) == ""
    assert SRC.batch_c13_text(dict(r, n_used=7)) == ""
    assert SRC.batch_c13_text(dict(r, check="REQ")) == ""
    assert SRC.batch_c13_text(dict(r, c13_share=0.4)) == ""
    assert SRC.batch_c13_text(dict(r, c_area=float("nan"))) == ""


def test_the_batch_13c_reading_lifts_a_pinned_orbitrap_4b_to_4a_with_the_13c_kind():
    iso = _rule_c([("C5H8O4", "[M-H]-", "agree", 12, 5, 5.3, 4.8),
                   ("C6H10O4", "[M-H]-", "agree", 12, 6, 7.4, 6.1)])    # wide 'agree' only: no fact
    out = _level_c(PAIRS, iso)
    r = out.loc[("C5H8O4", "[M-H]-")]
    assert r.evidence_level == "4a" and r.fact_kind == "ion: 13C" and r.fact_family == "ion"
    assert r.positive_fact == ("ion: own in-band isotope line 13C (batch rule C, 12 spectra at predicted S/N >= 10) "
                               "(C of the neutral)")
    assert r.c13_c_range == "5" and r.c13_c_resolved is True
    assert r.rung_facts == "4a: own isotope line"
    w = out.loc[("C6H10O4", "[M-H]-")]
    assert w.evidence_level == "4b" and w.positive_fact == "" and w.would_lift.startswith(DC.ORBI_4A_LIFT)
    assert "rule C's batch reading within max(1, 10 %)" in w.would_lift
    # the fact lifts nothing on an open split (the cluster's split stays open on the HNO3 twin) and prints nothing
    iso2 = _rule_c([("C5H8O4", "[M+NO3]-", "agree", 12, 5, 5.0, 5.0)])
    c = _level_c(PAIRS, iso2).loc[("C5H8O4", "[M+NO3]-")]
    assert c.evidence_level == "4c" and c.positive_fact == "" and c.batch_c13_fact != ""


def test_the_batch_13c_reading_lifts_one_rung_a_named_pair_reaches_3c_not_higher(monkeypatch):
    s = _summary(ORBI)
    s["reflists_active"] = [["contaminants_keller2008", "2008.2"]]
    iso = _rule_c([("C2HF3O2", "[M-H]-", "agree", 12, 2, 2.0, 2.0)])
    no = _level_c([("C2HF3O2", "[M-H]-")], None, summary=s).loc[("C2HF3O2", "[M-H]-")]
    assert no.evidence_level == "4b"                                   # no universe installed: no name lifts
    with_universe(monkeypatch, uv_named({"C2HF3O2": "trifluoroacetic acid"}))
    no = _level_c([("C2HF3O2", "[M-H]-")], None, summary=s).loc[("C2HF3O2", "[M-H]-")]
    assert no.evidence_level == "3c" and no.rung_base == "4b"           # 3c on a pinned 4b
    r = _level_c([("C2HF3O2", "[M-H]-")], iso, summary=s).loc[("C2HF3O2", "[M-H]-")]
    assert r.evidence_level == "3c" and r.rung_facts == "4a: own isotope line | 3c: single named compound"
    # 2.0 and 2.0 C read as 1, 2 or 3 C within max(1, 10 %): the count is not resolved (words only)
    assert r.fact_kind == "ion: " + SC.FACT_C13_OPEN and r.c13_c_range == "1-3" and str(r.c13_c_resolved) == "False"
    assert r.evidence.startswith("3c (ion confirmed by a measured line, split by exclusion + one compound for the formula in the universe, named by a lifting source)")


def test_a_tof_has_no_batch_13c_fact():
    iso = _rule_c([("C5H8O4", "[M-H]-", "agree", 12, 5, 5.0, 5.0)])
    out = _level_c(PAIRS, iso, summary=_summary(TOF), height=1e5)
    assert (out["batch_c13_fact"] == "").all()
    assert out.loc[("C5H8O4", "[M-H]-"), "evidence_level"] != "4a"


def test_the_batch_13c_reading_never_excludes_a_competitor():
    """Support only: the fact is read after pass B, so the competitors a pair has left do not move."""
    iso = _rule_c([(n, "[M-H]-", "agree", 12, int(n[1:].split("H")[0]), float(n[1:].split("H")[0]),
                    float(n[1:].split("H")[0])) for n in ACIDS])
    a = _level_c(PAIRS, None)
    b = _level_c(PAIRS, iso)
    assert (a["competitors_left"] == b["competitors_left"]).all()
    assert (a["n_competitors"].astype(str) == b["n_competitors"].astype(str)).all()
    moved = b.index[a["evidence_level"] != b["evidence_level"]]
    assert len(moved) and set(a.loc[moved, "evidence_level"]) == {"4b"}
    assert set(b.loc[moved, "evidence_level"]) <= {"4a", "2c"}


# --------------------------------------------------------------------------- 5: the positive-mode route fact
UR = ("[M+H]+", "[M+(CH4N2O)H]+")


def _pos_ts(neutrals, adducts=UR, *, own_signal=True, seed=7, spectra=60, unlinked=()):
    rng = np.random.default_rng(seed)
    trend = np.cumsum(rng.normal(0, 0.5, spectra))
    rows = []
    for n in neutrals:
        own = rng.normal(0, 0.4, spectra) if own_signal else np.zeros(spectra)
        for a in adducts:
            if n in unlinked:                             # each route its own walk: they do not co-vary
                own = rng.normal(0, 0.4, spectra)
            h = np.exp(10 + trend + own + rng.normal(0, 0.05 if own_signal else 0.4, spectra))
            rows += [dict(sample_item_id=f"s{j}", role="M0", neutral_formula=n, adduct=a, height=float(h[j]))
                     for j in range(spectra)]
    return pd.DataFrame(rows)


def _pos_facts(neutrals, adducts=UR, **kw):
    cm = RT.cm_groups(RT.ts_groups(_pos_ts(neutrals, adducts, **kw)))
    P = pd.DataFrame([dict(neutral_formula=n, adduct=a) for n in neutrals for a in adducts])
    return dict(zip(zip(P.neutral_formula, P.adduct), SRC.positive_route_facts(P, cm)))


def test_a_positive_run_calibrates_its_route_bar_and_reads_the_route_fact():
    neu = ACIDS + ["C5H9NO4"]
    f = _pos_facts(neu)
    t = f[("C5H8O4", "[M+H]+")]
    assert t.startswith("two routes co-vary beyond the run's common trend: [M+H]+ + [M+(CH4N2O)H]+ r ")
    assert "run bar r >= " in t and "the lower of both ways" in t
    assert f[("C5H8O4", "[M+(CH4N2O)H]+")].startswith("two routes co-vary beyond the run's common trend: "
                                                       "[M+(CH4N2O)H]+ + [M+H]+")
    assert DC.fact_kinds(t) == {"route"}
    assert f[("C5H9NO4", "[M+H]+")] == ""                 # an N neutral: (M - NH3).NH4+ / the urea twin
    # under the run's bar: no fact for a neutral whose two routes do not co-vary
    g = _pos_facts(ACIDS + ["C14H26O4"], unlinked=("C14H26O4",))
    assert g[("C5H8O4", "[M+H]+")] != "" and g[("C14H26O4", "[M+H]+")] == ""


def test_no_positive_route_fact_without_a_calibrated_bar():
    f = _pos_facts(ACIDS, own_signal=False)               # only the common trend: the common mode removes it
    assert set(f.values()) == {""}
    f = _pos_facts(ACIDS[:4])                             # < ROUTE_FACT_MIN_OWN own neutrals: no bar
    assert set(f.values()) == {""}


def test_a_route_ion_shared_with_another_neutral_takes_no_route_fact():
    # C4H6O4 [M+(CH4N2O)H]+ is the ion C5H11N2O5+; give C5H10N2O5 [M+H]+ the same ion (another levelled neutral)
    neu = ACIDS
    cm = RT.cm_groups(RT.ts_groups(_pos_ts(neu)))
    rows = [dict(neutral_formula=n, adduct=a) for n in neu for a in UR] + \
        [dict(neutral_formula="C5H10N2O5", adduct="[M+H]+")]
    P = pd.DataFrame(rows)
    f = dict(zip(zip(P.neutral_formula, P.adduct), SRC.positive_route_facts(P, cm)))
    assert f[("C4H6O4", "[M+H]+")] == "" and f[("C4H6O4", "[M+(CH4N2O)H]+")] == ""
    assert f[("C5H8O4", "[M+H]+")] != ""


def test_a_negative_run_keeps_its_route_rule():
    """The negative rule is unchanged: a negative source never reads the positive calibration."""
    neu = ACIDS + ["C5H9NO5"]
    out = _level([(n, a) for n in neu for a in ROUTES], _summary(ORBI), ts=_ts(neu), height=2e3)
    assert out.loc[("C5H8O4", "[M-H]-"), "route_fact"].startswith(
        "two routes co-vary beyond the run's common trend: [M-H]- + [M+NO3]- r ")
    assert "the lower of both ways" not in out.loc[("C5H8O4", "[M-H]-"), "route_fact"]


def test_a_positive_orbitrap_pair_reads_the_route_fact_in_its_level():
    s = _summary(ORBI)
    s["reagent"] = "Ur"
    neu = ACIDS
    out = _level([(n, a) for n in neu for a in UR], s, ts=_pos_ts(neu), height=2e3)
    r = out.loc[("C5H8O4", "[M+H]+")]
    assert r.route_fact.startswith("two routes co-vary beyond the run's common trend: [M+H]+ + [M+(CH4N2O)H]+")
    assert r.split_pinned and r.evidence_level == "4a" and r.fact_kind == "split: route" and r.fact_family == "split"
    assert r.evidence.startswith("4a (split measured) · ")
    c = out.loc[("C5H8O4", "[M+(CH4N2O)H]+")]
    assert c.route_fact and not c.split_pinned and c.evidence_level == "4c"     # the route fact pins no split


# --------------------------------------------------------------------------- 5: the calibration form
A_H, A_UR, A_NH4 = "[M+H]+", "[M+(CH4N2O)H]+", "[M+NH4]+"
BASE = [f"C{k}H{2 * k - 2}O4" for k in range(3, 18)]      # 15 CHO neutrals
#: 8 formula-neighbour deltas whose neighbours are no member of BASE (a decoy route there is no other neutral's own)
FREE_DELTAS = ("+O", "-O", "+O2", "-O2", "+H2O", "-H2O", "+H2", "-H2")


class _CM:
    """Common-mode series with EXACT Pearson r: centred orthonormal columns (QR), so r((n, A), (n, B)) is the r
    asked for and two series on different columns read r = 0."""

    def __init__(self, spectra=120, cols=110, seed=11):
        z = np.random.default_rng(seed).normal(size=(spectra, cols))
        self.Q = np.linalg.qr(z - z.mean(0))[0]
        self.k, self.cm, self.sids = 0, {}, [f"s{j:03d}" for j in range(spectra)]

    def z(self):
        self.k += 1
        return self.Q[:, self.k - 1]

    def put(self, key, x):
        self.cm[key] = pd.Series(x, index=self.sids)
        return x

    def pair(self, n, a, b, r):
        f = self.put((n, a), self.z())
        return f, self.put((n, b), r * f + np.sqrt(1 - r * r) * self.z())

    def copy_to(self, n, delta, b, x):
        """A decoy route: the formula neighbour n + delta on ``b`` carries the series ``x``."""
        y = RT.fadd(dict(RT.fcounts(n)), RT.BR_DELTAS[delta], 1)
        self.put((CH.format_formula({k: v for k, v in y.items() if v}), b), x)


def _facts(P_keys, cm):
    P = pd.DataFrame([dict(neutral_formula=n, adduct=a) for n, a in P_keys])
    return dict(zip(P_keys, SRC.positive_route_facts(P, cm)))


def test_the_route_calibration_constants_are_the_prespecified_ones():
    assert RT.ROUTE_FACT_GRID == tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
    assert RT.ROUTE_FACT_LR == 10.0 and RT.ROUTE_FACT_MIN_OWN == 5 and RT.ROUTE_FACT_NMIN == 20


def test_the_route_bar_needs_five_own_neutrals_and_lr_ten_against_decoy_routes():
    def cal(n_own, n_decoyed):
        c = _CM()
        for i, n in enumerate(BASE[:n_own]):
            _f, y = c.pair(n, A_H, A_UR, 0.92)
            if i < n_decoyed:                            # this neutral's 8 decoy routes co-vary as its own does
                for d in FREE_DELTAS:
                    c.copy_to(n, d, A_UR, y)
        return RT.route_calibration(c.cm, A_H, A_UR)
    assert cal(5, 0)["bar"] == 0.5 and cal(5, 0)["lr"] == np.inf      # 5 own, no decoy passes: LR inf passes
    assert cal(4, 0)["bar"] is None                                   # 4 own: below the minimum
    one = cal(15, 1)                                                  # median decoy count 1 of 15: LR 15 >= 10
    assert one["bar"] == 0.5 and one["lr"] == pytest.approx(15.0)
    two = cal(15, 2)                                                  # median decoy count 2: LR 7.5 < 10
    assert two["bar"] is None
    assert [r["lr"] for r in two["rows"] if r["bar"] <= 0.9] == pytest.approx([7.5] * 9)
    assert all(r["n_own"] == 0 for r in two["rows"] if r["bar"] > 0.9)


def _fake_cal(bars, calls):
    def f(cm, base, cluster):
        calls.append((base, cluster))
        b = bars.get((base, cluster))
        rows = [dict(bar=b, n_own=6, own=0.6, null_median=0.0, lr=np.inf)] if b is not None else []
        return dict(base=base, cluster=cluster, n=10, rows=rows, bar=b, lr=np.inf if b is not None else np.nan)
    return f


def _three_pairs():
    c = _CM()
    for n, r in (("C5H8O4", 0.8), ("C6H10O4", 0.65), ("C7H12O4", 0.3)):
        c.pair(n, A_H, A_UR, r)
    return c.cm, [(n, a) for n in ("C5H8O4", "C6H10O4", "C7H12O4") for a in (A_H, A_UR)]


def test_each_route_pair_calibrates_both_ways_and_keeps_the_lower_qualifying_bar(monkeypatch):
    cm, keys = _three_pairs()
    calls = []
    # only the second direction qualifies: its bar decides
    monkeypatch.setattr(RT, "route_calibration", _fake_cal({(A_H, A_UR): None, (A_UR, A_H): 0.7}, calls))
    f = _facts(keys, cm)
    assert set(calls) == {(A_H, A_UR), (A_UR, A_H)}
    assert f[("C5H8O4", A_H)] and f[("C5H8O4", A_UR)] and not f[("C6H10O4", A_H)]
    assert "run bar r >= 0.70" in f[("C5H8O4", A_H)] and f"calibrated {A_UR} -> {A_H}" in f[("C5H8O4", A_H)]
    # only the first direction qualifies
    monkeypatch.setattr(RT, "route_calibration", _fake_cal({(A_H, A_UR): 0.6, (A_UR, A_H): None}, []))
    f = _facts(keys, cm)
    assert f[("C6H10O4", A_H)] and f"calibrated {A_H} -> {A_UR}" in f[("C6H10O4", A_H)]
    # both qualify: the LOWER bar (0.60) -- r 0.80 and 0.65 pass, r 0.30 does not; under the higher (0.90) none would
    monkeypatch.setattr(RT, "route_calibration", _fake_cal({(A_H, A_UR): 0.9, (A_UR, A_H): 0.6}, []))
    f = _facts(keys, cm)
    assert f[("C5H8O4", A_H)] and f[("C6H10O4", A_H)] and f[("C6H10O4", A_UR)]
    assert not f[("C7H12O4", A_H)] and not f[("C7H12O4", A_UR)]
    assert "run bar r >= 0.60" in f[("C6H10O4", A_H)] and "r 0.65 over 120 spectra" in f[("C6H10O4", A_H)]
    # ... and mirrored (the lower bar on the other direction): still the lower bar, whichever direction is tried first
    monkeypatch.setattr(RT, "route_calibration", _fake_cal({(A_H, A_UR): 0.6, (A_UR, A_H): 0.9}, []))
    f = _facts(keys, cm)
    assert f[("C6H10O4", A_H)] and f[("C6H10O4", A_UR)] and not f[("C7H12O4", A_H)]
    assert "run bar r >= 0.60" in f[("C6H10O4", A_H)]
    # neither qualifies: no fact
    monkeypatch.setattr(RT, "route_calibration", _fake_cal({}, []))
    assert set(_facts(keys, cm).values()) == {""}


def _linked(adducts, neutrals=BASE[:10], r=0.9):
    c = _CM(cols=len(neutrals) * len(adducts) + 2)
    for n in neutrals:
        f = c.put((n, adducts[0]), c.z())
        for a in adducts[1:]:
            c.put((n, a), r * f + np.sqrt(1 - r * r) * c.z())
    return c.cm, [(n, a) for n in neutrals for a in adducts]


def test_every_route_pair_of_distinct_classes_reads_its_own_fact_and_one_class_reads_none():
    cm, keys = _linked((A_H, A_UR, A_NH4))
    f = _facts(keys, cm)
    t = f[("C5H8O4", A_H)]
    assert f"{A_H} + {A_UR} r " in t and f"{A_H} + {A_NH4} r " in t      # two route pairs, two facts
    assert f"{A_NH4} + {A_UR} r " in f[("C5H8O4", A_NH4)]
    # two adducts of ONE route class (ammonium) are no second route, however they co-vary
    cm, keys = _linked((A_NH4, "[M+^NH4]+"))
    assert RT.route_calibration(cm, A_NH4, "[M+^NH4]+")["bar"] is not None
    assert set(_facts(keys, cm).values()) == {""}


def test_the_positive_rule_reads_only_positive_adducts():
    cm, keys = _linked(("[M-H]-", "[M+NO3]-"))
    assert RT.route_calibration(cm, "[M-H]-", "[M+NO3]-")["bar"] is not None
    assert set(_facts(keys, cm).values()) == {""}


def test_a_15n_labelled_neutral_takes_no_positive_route_fact():
    cm, keys = _linked((A_H, A_UR), neutrals=BASE[:10] + ["C5H9^NO4", "C6H11NO4"])
    f = _facts(keys, cm)
    assert f[("C5H8O4", A_H)] != ""
    assert f[("C5H9^NO4", A_H)] == "" and f[("C5H9^NO4", A_UR)] == ""
    assert f[("C6H11NO4", A_H)] == ""


def test_the_positive_route_fact_is_read_on_an_orbitrap_only():
    neu = ACIDS
    groups = RT.ts_groups(_pos_ts(neu))
    P = pd.DataFrame([dict(neutral_formula=n, adduct=a) for n in neu for a in UR])
    src = types.SimpleNamespace(summary=dict(reagent="Ur"))
    orbi = SRC.route_facts(src, types.SimpleNamespace(engine_channels=list(UR), klass="orbitrap"), P, groups)
    assert any(orbi)
    tof = SRC.route_facts(src, types.SimpleNamespace(engine_channels=list(UR), klass="tof"), P, groups)
    assert tof == [""] * len(P)


def test_the_batch_13c_reading_needs_carbon_in_the_neutral():
    iso = _rule_c([("C5H8O4", "[M-H]-", "agree", 12, 5, 5.0, 5.0), ("H2SO4", "[M-H]-", "agree", 12, 5, 5.0, 5.0)])
    iso["c13_share"] = 1.0
    src = types.SimpleNamespace(inputs=types.SimpleNamespace(iso_checks=iso), main=None)
    P = pd.DataFrame([dict(neutral_formula="C5H8O4", adduct="[M-H]-"), dict(neutral_formula="H2SO4", adduct="[M-H]-")])
    out = SRC.batch_c13_facts(src, types.SimpleNamespace(tof_axis=None), P)
    assert out[0].startswith(SC.FACT_C13_OPEN + " (batch rule C") and out[1] == ""      # 5.0 / 5.0 C admit 4-6
    assert SRC.batch_c13_ranges(src, types.SimpleNamespace(tof_axis=None), P) == ["4-6", ""]


def test_the_batch_13c_text_is_written_only_as_a_fact_of_the_4a_rung():
    """A pinned pair under the fluorine 5a ceiling keeps its rule-C reading in batch_c13_fact, but the reading decides
    nothing there: positive_fact does not print it (no level changes)."""
    import tests.test_levels_decide as TD
    k = ("C10H16O4", "[M-H]-")
    row = dict(neutral_formula=k[0], adduct=k[1],
               batch_c13_fact="13C (batch rule C, 12 spectra at predicted S/N >= 10)")
    up = TD._one(row)
    assert up.evidence_level == "4a" and up.fact_kind == "ion: 13C"
    assert up.positive_fact == ("ion: own in-band isotope line 13C (batch rule C, 12 spectra at predicted S/N >= 10) "
                                "(C of the neutral)")
    capped = TD._one(dict(row, below=True), below={k: dict(setters=["unconfirmed fluorine"])})
    assert capped.evidence_level == "5a" and capped.split_pinned
    assert capped.positive_fact == "" and "fluorine 5a ceiling" in capped.tag_kinds.split("|")


# --------------------------------------------------------------------------- 2a: the honest label (+-2 C)
def test_the_batch_13c_fact_reads_count_not_resolved_where_its_readings_admit_another_count():
    """The label reads the observed readings' carbon range (source.batch_c13_range): '13C'
    only where both readings admit nC alone under |c - n'| <= max(1, 0.10 n'), else scale.FACT_C13_OPEN. The old
    band-only check (`batch_c13_resolved`, +-2 C from nC >= 20) stays a function and decides nothing."""
    assert [SRC.batch_c13_resolved(n) for n in (1, 5, 10, 19, 19.9, 20, 25, 40)] == \
        [True, True, True, True, True, False, False, False]
    r = dict(check="C", verdict="agree", n_used=12, n_carbon=19, c_area=19.5, c_height=18.6, ion="")
    assert SRC.batch_c13_range(r) == [18, 19, 20]
    assert SRC.batch_c13_text(r) == SC.FACT_C13_OPEN + " (batch rule C, 12 spectra at predicted S/N >= 10)"
    # 21.9 and 18.1 straddle 20: 19 and 21 C each miss one reading, so the readings admit 20 alone -- resolved, though
    # the band-only check called every nC >= 20 open
    r = dict(r, n_carbon=20, c_area=21.9, c_height=18.1)
    assert SRC.batch_c13_range(r) == [20]
    assert SRC.batch_c13_text(r) == "13C (batch rule C, 12 spectra at predicted S/N >= 10)"
    r = dict(r, n_carbon=4, c_area=3.6, c_height=4.4)          # 3 and 5 C miss one reading each: resolved
    assert SRC.batch_c13_range(r) == [4]
    assert SRC.batch_c13_text(r) == "13C (batch rule C, 12 spectra at predicted S/N >= 10)"


def test_the_batch_13c_label_reaches_the_positive_fact_fact_kind_and_flag():
    iso = _rule_c([("C5H8O4", "[M-H]-", "agree", 12, 5, 5.3, 4.8)])
    r = _level_c(PAIRS, iso).loc[("C5H8O4", "[M-H]-")]
    assert r.evidence_level == "4a" and r.fact_kind == "ion: 13C" and str(r.c13_c_resolved) == "True"
    assert r.c13_c_range == "5"
    # a 20 C ion read 20.3 / 19.8 (19-22 C admitted): still 4a, labelled honestly
    big = "C20H38O4"
    iso = _rule_c([(big, "[M-H]-", "agree", 12, 20, 20.3, 19.8)])
    r = _level_c(PAIRS + [(big, a) for a in ROUTES], iso).loc[(big, "[M-H]-")]
    assert r.evidence_level == "4a" and r.fact_kind == "ion: " + SC.FACT_C13_OPEN
    assert str(r.c13_c_resolved) == "False" and r.c13_c_range == "19-22"
    assert r.positive_fact.startswith("ion: own in-band isotope line 13C line in band (count not resolved) (batch rule "
                                      "C, 12 spectra")
    assert r.rung_facts == "4a: own isotope line"
    w = _level_c(PAIRS, None).loc[("C6H10O4", "[M-H]-")]
    assert w.c13_c_resolved == ""
