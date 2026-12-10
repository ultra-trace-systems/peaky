"""Offline tests for batch/sampling.py -- greedy presence set-cover selection.
Run: python3 tests/test_sampling.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peaky.batch import sampling as SS  # noqa: E402

PASS = FAIL = 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok  {name}")
    else: FAIL += 1; print(f"FAIL  {name}  {detail}")


T0 = pd.Timestamp("2025-10-01 21:00:00", tz="UTC")


def make_batch(spec: dict, *, minutes: int = 10, height: float = 500.0):
    """spec: sample_id -> iterable of m/z values present in that sample (each at
    `height` cps). Samples are stamped `minutes` apart in the given order."""
    rows = []
    for i, (sid, mzs) in enumerate(spec.items()):
        t = T0 + pd.Timedelta(minutes=minutes * i)
        for mz in mzs:
            rows.append(dict(sample_item_id=sid, sample_item_name=str(t),
                             datetime_utc=t, mz=float(mz), height=height))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# sample_table basics
# ---------------------------------------------------------------------------
bg = list(range(100, 120))                     # 20 shared background bins
pk = make_batch({f"s{i:02d}": bg for i in range(6)})
tab = SS.sample_table(pk)
check("sample_table: one row per sample", len(tab) == 6, len(tab))
check("sample_table: tic = sum of heights", np.isclose(tab["tic"].iloc[0], 20 * 500.0))
check("sample_table: n_peaks counted", set(tab["n_peaks"]) == {20}, set(tab["n_peaks"]))
check("is_per_peak: per-peak table", SS.is_per_peak(pk))
check("is_per_peak: per-sample table is not", not SS.is_per_peak(tab))

# ---------------------------------------------------------------------------
# redundancy: two near-identical RICH samples + one SPARSE sample holding unique
# bins. Arg-max-by-brightness would take rich-rich; the cover takes rich then
# sparse because the second rich sample adds nothing new.
# ---------------------------------------------------------------------------
rich = list(range(200, 260))                    # 60 bins
spec = {"richA": rich, "richB": rich, "sparse": [300, 301, 302], "dupS": [300, 301, 302]}
spec.update({f"bgA{i}": bg for i in range(4)})  # background-only samples
spec["richA"] = spec["richA"] + bg              # rich samples also hold the background
spec["richB"] = spec["richB"] + bg
sel = SS.select_cover_samples(make_batch(spec), k_min=2, min_gain=0.5)
meta = sel.attrs["selection"]
order = sel["sample_item_id"].tolist()
check("cover: first pick is the sample holding the most distinct bins",
      order[0] == "richA", order)
check("cover: second pick is a SPARSE sample (unique bins), not the twin rich one",
      order[1] in ("sparse", "dupS") and "richB" not in order[:2], order)
check("cover: bins_new records the marginal gain (80 then 3)",
      sel["bins_new"].tolist()[:2] == [80, 3], sel["bins_new"].tolist())
check("cover: coverage is cumulative and reaches 1.0",
      sel["coverage"].is_monotonic_increasing and np.isclose(sel["coverage"].iloc[-1], 1.0),
      sel["coverage"].tolist())
check("cover: table is in pick order with a 1-based pick column",
      sel["pick"].tolist() == list(range(1, len(sel) + 1)), sel["pick"].tolist())
check("cover: meta records method/k/n_bins/achieved_coverage/stop_reason",
      meta["method"] == "presence-cover" and meta["k"] == len(sel)
      and meta["n_bins"] == 83 and np.isclose(meta["achieved_coverage"], 1.0)
      and meta["stop_reason"] in (SS.STOP_GAIN, SS.STOP_EXHAUSTED), meta)
check("cover: meta records the binning tolerance = BATCH_TOL_PPM (the merge's too)",
      meta["tol_ppm"] == SS.BATCH_TOL_PPM == 6.0, meta.get("tol_ppm"))
from peaky.batch import assign_batch as _AB  # noqa: E402
check("assign_batch.DEFAULT_TOL_PPM IS sampling.BATCH_TOL_PPM (selection == merge binning)",
      _AB.DEFAULT_TOL_PPM == SS.BATCH_TOL_PPM)
check("cover: schema has sample_item_id/role/pick/bins_new/coverage",
      {"sample_item_id", "role", "pick", "bins_new", "coverage"} <= set(sel.columns),
      list(sel.columns))
check("select_cover_sample_ids == table ids",
      SS.select_cover_sample_ids(make_batch(spec), k_min=2, min_gain=0.5) == order)

# ---------------------------------------------------------------------------
# the tolerance is not just a LABEL: BATCH_TOL_PPM must be what the universe was
# actually binned at. `meta['tol_ppm']` is copied from the parameter, so it stays
# 6.0 even if the call silently fell back to timeseries.DEFAULT_TOL_PPM -- and a
# false provenance record is worse than none. Pin the BINS instead.
#
# Fixture: 4 well-separated m/z, each with a partner 5.5 ppm away -- BETWEEN the
# two tolerances. At 6.0 ppm each pair gap-chains into ONE bin (universe 4); at
# 5.0 ppm the pairs split (universe 8). `a_low` holds every low member, `b_high`
# every high one, `c_both` all eight -- ids ordered so the 6.0 ppm three-way tie
# resolves to `a_low` and the 5.0 ppm universe forces `c_both`, making the PICK
# itself, not only the bin count, report which tolerance was used.
# ---------------------------------------------------------------------------
from peaky.batch import timeseries as TS  # noqa: E402
check("the two tolerances still differ (this test is vacuous if they converge)",
      TS.DEFAULT_TOL_PPM != SS.BATCH_TOL_PPM, (TS.DEFAULT_TOL_PPM, SS.BATCH_TOL_PPM))
_lo = [100.0, 150.0, 200.0, 250.0]
_hi = [m * (1 + 5.5e-6) for m in _lo]            # +5.5 ppm: merges at 6.0, splits at 5.0
pk_tol = make_batch({"c_both": _lo + _hi, "b_high": _hi, "a_low": _lo})
n_at_batch = TS.build_matrix(pk_tol, tol_ppm=SS.BATCH_TOL_PPM)[0].shape[1]
n_at_default = TS.build_matrix(pk_tol, tol_ppm=TS.DEFAULT_TOL_PPM)[0].shape[1]
check("tol fixture: the two tolerances really give different universes (4 vs 8)",
      (n_at_batch, n_at_default) == (4, 8), (n_at_batch, n_at_default))
sel_tol = SS.select_cover_samples(pk_tol, k_min=1, min_gain=0.5)
mt = sel_tol.attrs["selection"]
check("tol: the universe is the one BATCH_TOL_PPM bins, not the timeseries default",
      mt["n_bins_total"] == n_at_batch and mt["n_bins_total"] != n_at_default, mt)
check("tol: and the PICK follows -- at 6.0 ppm 'a_low' alone covers all 4 bins",
      sel_tol["sample_item_id"].tolist() == ["a_low"]
      and sel_tol["bins_new"].tolist() == [4], sel_tol["sample_item_id"].tolist())
# the parameter is threaded too, not just the constant: ask for the default
# tolerance and the universe (and the pick) change to the split one.
sel_tol5 = SS.select_cover_samples(pk_tol, k_min=1, min_gain=0.5,
                                   tol_ppm=TS.DEFAULT_TOL_PPM)
m5t = sel_tol5.attrs["selection"]
check("tol: an explicit tol_ppm reaches build_matrix (8 bins, only 'c_both' has them)",
      m5t["n_bins_total"] == n_at_default and m5t["tol_ppm"] == TS.DEFAULT_TOL_PPM
      and sel_tol5["sample_item_id"].tolist() == ["c_both"],
      (m5t, sel_tol5["sample_item_id"].tolist()))

# ---------------------------------------------------------------------------
# prevalence gate: a bin seen in ONE sample only never enters the universe, and
# coverage is computed over the gated universe.
# ---------------------------------------------------------------------------
spec2 = {f"s{i}": bg for i in range(8)}
spec2["s3"] = bg + [999.0]                      # a singleton bin in s3 only
spec2["s5"] = bg + [500.0]; spec2["s6"] = bg + [500.0]   # a 2-sample bin
sel2 = SS.select_cover_samples(make_batch(spec2), k_min=1, min_gain=0.5)
m2 = sel2.attrs["selection"]
check("gate: singleton bin excluded from the universe (n_bins = 21, 1 gated)",
      m2["n_bins"] == 21 and m2["n_bins_gated"] == 1 and m2["n_bins_total"] == 22, m2)
check("gate: the singleton's sample is NOT preferred (s5 or s6 picked first)",
      sel2["sample_item_id"].iloc[0] in ("s5", "s6"), sel2["sample_item_id"].tolist())
check("gate: coverage 1.0 over the gated universe after one pick",
      np.isclose(sel2["coverage"].iloc[0], 1.0), sel2["coverage"].tolist())
sel2b = SS.select_cover_samples(make_batch(spec2), k_min=1, min_gain=0.5, min_prevalence=1)
check("gate: min_prevalence=1 keeps every bin",
      sel2b.attrs["selection"]["n_bins"] == 22, sel2b.attrs["selection"])

# ---------------------------------------------------------------------------
# stop rules
# ---------------------------------------------------------------------------
# (a) gain-floor: 3 samples each holding a big exclusive block, then a long tail
# of samples each adding ONE tiny 2-sample bin (< 0.5 % of the universe).
rng = np.random.default_rng(0)
big = {"b0": list(range(1000, 1400)), "b1": list(range(2000, 2300)), "b2": list(range(3000, 3200))}
spec3 = {k: v + bg for k, v in big.items()}
spec3.update({k + "x": v + bg for k, v in big.items()})   # twins: the blocks pass the gate
for i in range(40):                             # tail: each pair shares one unique bin
    spec3[f"t{i:02d}a"] = bg + [5000 + i]
    spec3[f"t{i:02d}b"] = bg + [5000 + i]
sel3 = SS.select_cover_samples(make_batch(spec3), k_min=3, k_max=30, min_gain=0.005)
m3 = sel3.attrs["selection"]
check("stop: gain-floor after k_min (3 big picks, tail rejected)",
      m3["stop_reason"] == SS.STOP_GAIN and m3["k"] == 3
      and sel3["sample_item_id"].tolist() == ["b0", "b1", "b2"], m3)
check("stop: next_gain recorded as the rejected pick's fraction",
      0 < m3["next_gain"] < 0.005, m3)
check("stop: achieved coverage < 1 (the tail bins are uncovered)",
      m3["achieved_coverage"] < 1.0, m3)
check("k_max_warning: None on a gain-floor stop", SS.k_max_warning(m3) is None)

# (b) k_min defers the gain floor: with k_min=6 the tail IS taken up to 6
sel3b = SS.select_cover_samples(make_batch(spec3), k_min=6, k_max=30, min_gain=0.005)
check("stop: k_min=6 takes 3 big + 3 tail picks before the gain floor applies",
      sel3b.attrs["selection"]["k"] == 6 and sel3b.attrs["selection"]["stop_reason"] == SS.STOP_GAIN,
      sel3b.attrs["selection"])
check("stop: tail picks are 'cover' role with bins_new = 1",
      sel3b["role"].tolist() == ["cover"] * 6 and sel3b["bins_new"].tolist()[3:] == [1, 1, 1],
      sel3b[["role", "bins_new"]].to_dict("records"))

# (c) k_max binds while still gaining -> 'k_max' + a warning
spec4 = {f"u{i:02d}": bg + [7000 + i, 7000 + i + 0.0] for i in range(20)}
for i in range(20):                             # every exclusive bin shared by a twin
    spec4[f"v{i:02d}"] = bg + [7000 + i]
sel4 = SS.select_cover_samples(make_batch(spec4), k_min=2, k_max=5, min_gain=0.0)
m4 = sel4.attrs["selection"]
check("stop: k_max binds -> stop_reason 'k_max', k == k_max",
      m4["stop_reason"] == SS.STOP_KMAX and m4["k"] == 5, m4)
check("k_max_warning: text names k_max and the achieved coverage",
      (SS.k_max_warning(m4) or "").startswith("selection hit k_max=5"), SS.k_max_warning(m4))
check("describe: one line mentioning the stop reason",
      "stop=k_max" in SS.describe(m4), SS.describe(m4))

# (c2) the gain-floor BOUNDARY. The stop test is `gain < floor`, so a pick adding
# EXACTLY the floor is still taken. 100 universe bins at min_gain 0.05 -> floor 5.
core90 = list(range(1000, 1090))                 # 90 bins, in s0 AND s1
blkA, blkB = list(range(1100, 1105)), list(range(1200, 1205))    # 5 bins each, paired
spec_f = {"s0": core90, "s1": core90, "s2": blkA, "s3": blkA, "s4": blkB, "s5": blkB}
self_ = SS.select_cover_samples(make_batch(spec_f), k_min=1, min_gain=0.05)
mf = self_.attrs["selection"]
check("floor: 100 universe bins, so min_gain 0.05 is a 5-bin floor",
      mf["n_bins"] == 100, mf)
check("floor: a pick adding EXACTLY the floor (5 of 100) is ACCEPTED",
      mf["k"] == 3 and self_["bins_new"].tolist() == [90, 5, 5]
      and mf["stop_reason"] == SS.STOP_EXHAUSTED, (mf, self_["bins_new"].tolist()))
# the same shape one bin below the floor stops instead
core92 = list(range(1000, 1092))                 # 92 bins
blkA2, blkB2 = list(range(1100, 1104)), list(range(1200, 1204))  # 4 bins each
spec_g = {"s0": core92, "s1": core92, "s2": blkA2, "s3": blkA2, "s4": blkB2, "s5": blkB2}
mg = SS.select_cover_samples(make_batch(spec_g), k_min=1, min_gain=0.05).attrs["selection"]
check("floor: a pick one bin BELOW the floor (4 of 100) stops with gain-floor",
      mg["n_bins"] == 100 and mg["k"] == 1 and mg["stop_reason"] == SS.STOP_GAIN
      and np.isclose(mg["next_gain"], 0.04)
      and np.isclose(mg["achieved_coverage"], 0.92), mg)

# the floor is a fraction of the GATED universe, not of every bin: 400 singletons
# (prevalence 1) are gated out. Taken over n_bins_total (500) the floor would be
# 25 bins and the 5-bin picks above would be rejected.
spec_h = {k: list(v) for k, v in spec_f.items()}
_singles = list(range(9000, 9400))               # 400 bins, each in ONE sample
for i, sid in enumerate(spec_h):
    spec_h[sid] = spec_h[sid] + _singles[i * 67:(i + 1) * 67]
mh_ = SS.select_cover_samples(make_batch(spec_h), k_min=1, min_gain=0.05).attrs["selection"]
check("floor: singletons are gated out of the universe (100 of 500 bins kept)",
      mh_["n_bins"] == 100 and mh_["n_bins_total"] == 500 and mh_["n_bins_gated"] == 400, mh_)
check("floor: the floor scales with the GATED universe, so the 5-bin picks still stand",
      mh_["k"] == 3 and mh_["stop_reason"] == SS.STOP_EXHAUSTED, mh_)

# (d) exhausted: every universe bin covered before k_min -> pad to k_min with the
# richest remaining samples, role 'pad', bins_new 0
spec5 = {"a": bg + [50, 51], "b": bg + [50, 51], "c": bg, "d": bg, "e": bg, "f": bg,
         "g": bg, "h": bg}
pk5 = make_batch(spec5)
pk5.loc[pk5.sample_item_id == "h", "height"] = 5000.0      # h is the richest pad
sel5 = SS.select_cover_samples(pk5, k_min=3, min_gain=0.005)
m5 = sel5.attrs["selection"]
check("stop: exhausted after 1 pick (a or b covers everything)",
      m5["stop_reason"] == SS.STOP_EXHAUSTED and sel5["sample_item_id"].iloc[0] in ("a", "b"), m5)
check("pad: padded to k_min=3, pads are role 'pad' with bins_new 0",
      len(sel5) == 3 and sel5["role"].tolist() == ["cover", "pad", "pad"]
      and sel5["bins_new"].tolist()[1:] == [0, 0], sel5[["sample_item_id", "role", "bins_new"]].to_dict("records"))
check("pad: richest remaining sample (h) is the first pad",
      sel5["sample_item_id"].iloc[1] == "h", sel5["sample_item_id"].tolist())

# the pad's OTHER tie-break: equal-TIC samples keep the matrix's (sorted-id) row
# order, which needs the sort to be STABLE. Small ties hide this -- numpy falls
# back to insertion sort below ~16 elements, which is stable whatever `kind` says
# -- so tie on 24 samples, with ONE richer sample to give an unstable sort
# something to partition around.
spec5b = {f"s{i:02d}": bg for i in range(24)}   # identical: every sample covers all
pk5b = make_batch(spec5b)
pk5b.loc[pk5b.sample_item_id == "s05", "height"] = 5000.0    # the one rich sample
sel5b = SS.select_cover_samples(pk5b, k_min=5, min_gain=0.005)
check("pad: equal-TIC pads follow sorted sample_item_id (the sort is stable)",
      sel5b["sample_item_id"].tolist() == ["s00", "s05", "s01", "s02", "s03"]
      and sel5b["role"].tolist() == ["cover"] + ["pad"] * 4,
      sel5b["sample_item_id"].tolist())

# (e) n <= k_min -> all samples taken
tiny = make_batch({"a": bg, "b": bg + [60], "c": bg + [60]})
selt = SS.select_cover_samples(tiny)
check("tiny batch (n=3 <= k_min): all 3 taken", len(selt) == 3
      and selt.attrs["selection"]["k"] == 3, selt.attrs["selection"])
one = make_batch({"only": bg})
sel1 = SS.select_cover_samples(one)
check("1-sample batch: the sample is taken (gate relaxed to prevalence >= 1)",
      len(sel1) == 1 and sel1.attrs["selection"]["n_bins"] == 20, sel1.attrs["selection"])

# ---------------------------------------------------------------------------
# determinism + input validation
# ---------------------------------------------------------------------------
a1 = SS.select_cover_samples(make_batch(spec3))
a2 = SS.select_cover_samples(make_batch(spec3))
check("deterministic: identical picks on re-run",
      a1["sample_item_id"].tolist() == a2["sample_item_id"].tolist()
      and a1.attrs["selection"] == a2.attrs["selection"])
# tie-break: equal-gain samples resolve to the lexicographically smallest id (the
# matrix is pivoted on the sample id and argmax takes the first maximum).
twin20 = list(range(600, 620))                  # the SAME 20 bins in both samples
tb = SS.select_cover_samples(make_batch({"aaa": twin20, "bbb": twin20}),
                             k_min=1, min_gain=0.5)
check("tie-break: two identical samples -> the smaller sample_item_id is picked",
      tb["sample_item_id"].tolist() == ["aaa"], tb["sample_item_id"].tolist())
tb2 = SS.select_cover_samples(make_batch({"zzz": twin20, "bbb": twin20}),
                              k_min=1, min_gain=0.5)
check("tie-break: renaming the winner flips the pick (id order, not input order)",
      tb2["sample_item_id"].tolist() == ["bbb"], tb2["sample_item_id"].tolist())
a_sh = SS.select_cover_samples(
    make_batch(spec3).sample(frac=1.0, random_state=7).reset_index(drop=True))
check("tie-break: shuffled input rows give an identical selection",
      a_sh["sample_item_id"].tolist() == a1["sample_item_id"].tolist()
      and a_sh["bins_new"].tolist() == a1["bins_new"].tolist()
      and a_sh.attrs["selection"] == a1.attrs["selection"],
      a_sh["sample_item_id"].tolist())
try:
    SS.select_cover_samples(tab)                # per-sample table -> no mz/height
    check("per-sample table raises ValueError", False, "no error")
except ValueError:
    check("per-sample table raises ValueError", True)
empty = pd.DataFrame(columns=["sample_item_id", "datetime_utc", "height", "mz"])
esel = SS.select_cover_samples(empty)
check("empty peaks -> empty selection with role column + meta",
      len(esel) == 0 and "role" in esel.columns and esel.attrs["selection"]["k"] == 0,
      list(esel.columns))
# degenerate batch: every picked peak has zero height, so no bin clears ANY
# prevalence gate -- not even the >= 1 fallback -- and the universe is empty.
# It must come back empty like an empty matrix, NOT pad k_min samples whose
# coverage is the mean of an empty array (NaN, which json writes as a bare
# `NaN` token that strict parsers reject).
zed = make_batch({"a": bg, "b": bg, "c": bg}, height=0.0)
zsel = SS.select_cover_samples(zed, k_min=2)
zm = zsel.attrs["selection"]
check("all-zero heights -> empty selection, finite coverage",
      len(zsel) == 0 and zm["k"] == 0 and zm["achieved_coverage"] == 0.0, zm)
check("all-zero heights -> the empty universe is still reported",
      zm["n_bins"] == 0 and zm["n_bins_total"] == 20 and zm["n_bins_gated"] == 20, zm)
try:
    check("all-zero heights -> the meta round-trips through strict JSON",
          json.loads(json.dumps(zm, allow_nan=False))["n_bins"] == 0, zm)
except ValueError as exc:
    check("all-zero heights -> the meta round-trips through strict JSON", False, str(exc))
nc = make_batch(spec3).drop(columns=["datetime_utc", "sample_item_name"])
check("no clock / name columns -> still selects", len(SS.select_cover_samples(nc)) >= 3)

# ---------------------------------------------------------------------------
# pooled groups: one greedy over the pool, per-group coverage recorded, and a
# quiet group is NOT starved because presence (not brightness) is the objective
# ---------------------------------------------------------------------------
LOUD, QUIET = "zone 1", "zone 2"
spec6 = {}
for i in range(8):
    spec6[f"L{i}"] = bg + list(range(400 + 5 * i, 400 + 5 * i + 5))   # loud: 5 unique bins each
for i in range(8):
    spec6[f"Q{i}"] = bg + list(range(600 + 5 * i, 600 + 5 * i + 5))   # quiet: same structure
pool = make_batch(spec6)
pool["sample_batch_name"] = np.where(pool.sample_item_id.str.startswith("L"), LOUD, QUIET)
pool.loc[pool.sample_batch_name == LOUD, "height"] *= 100           # loud group 100x brighter
for i in range(8):                                                   # every bin in >= 2 samples
    twin = pool[pool.sample_item_id == f"L{i}"].assign(sample_item_id=f"L{i}x")
    twin2 = pool[pool.sample_item_id == f"Q{i}"].assign(sample_item_id=f"Q{i}x")
    pool = pd.concat([pool, twin, twin2], ignore_index=True)
psel = SS.select_cover_samples(pool, group_col="sample_batch_name", k_min=2, min_gain=0.0, k_max=16)
pm = psel.attrs["selection"]
check("pool: group column carried on the selected rows",
      "sample_batch_name" in psel.columns and set(psel["sample_batch_name"]) == {LOUD, QUIET},
      list(psel.columns))
check("pool: per-group coverage recorded for both groups",
      set(pm["coverage_by_group"]) == {LOUD, QUIET}, pm)
check("pool: the QUIET (100x dimmer) group is fully covered too",
      np.isclose(pm["coverage_by_group"][QUIET], 1.0), pm["coverage_by_group"])
check("pool: picks_by_group counts sum to k",
      sum(pm["picks_by_group"].values()) == pm["k"], pm)
try:
    SS.select_cover_samples(pool, group_col="nope")
    check("pool: missing group_col raises KeyError", False, "no error")
except KeyError:
    check("pool: missing group_col raises KeyError", True)

# per-group coverage below 1.0: a budget too small to reach the quiet group's
# exclusive blocks must report the SHORTFALL. 4 loud blocks of 50 bins and 3
# quiet blocks of 10, every block held by exactly 2 samples (so all pass the
# prevalence gate); k_max 5 buys the 4 loud blocks and ONE quiet block.
spec7 = {}
for i in range(4):
    spec7[f"L{i}a"] = list(range(200 + 50 * i, 250 + 50 * i))
    spec7[f"L{i}b"] = list(spec7[f"L{i}a"])
for i in range(3):
    spec7[f"Q{i}a"] = list(range(600 + 10 * i, 610 + 10 * i))
    spec7[f"Q{i}b"] = list(spec7[f"Q{i}a"])
pool7 = make_batch(spec7)
pool7["sample_batch_name"] = np.where(
    pool7["sample_item_id"].str.startswith("L"), LOUD, QUIET)
pool7.loc[pool7.sample_batch_name == LOUD, "height"] *= 100     # loud = 100x brighter
sel7 = SS.select_cover_samples(pool7, group_col="sample_batch_name",
                               k_min=2, k_max=5, min_gain=0.0)
m7 = sel7.attrs["selection"]
check("pool: the budget binds before the quiet blocks are covered",
      m7["stop_reason"] == SS.STOP_KMAX and m7["k"] == 5
      and m7["n_bins"] == 230, m7)
check("pool: the quiet group's coverage is the EXACT covered fraction (10 of 30)",
      np.isclose(m7["coverage_by_group"][QUIET], round(10 / 30, 4))
      and m7["coverage_by_group"][LOUD] == 1.0, m7["coverage_by_group"])
check("pool: picks_by_group splits 4 loud / 1 quiet",
      m7["picks_by_group"] == {LOUD: 4, QUIET: 1}, m7["picks_by_group"])
check("pool: achieved coverage is the pooled fraction (210 of 230), not a group's",
      np.isclose(m7["achieved_coverage"], round(210 / 230, 4)), m7["achieved_coverage"])
check("pool: the shortfall is the budget -- k_max 8 covers every group",
      all(v == 1.0 for v in SS.select_cover_samples(
          pool7, group_col="sample_batch_name", k_min=2, k_max=8, min_gain=0.0
      ).attrs["selection"]["coverage_by_group"].values()))

# a NULL group value is a real state: the pool hands the selector the whole table
# and only drops the ungrouped rows when it builds its own group list. The labels
# must be normalised to str BEFORE the sort (on pandas >= 3 `astype(str)` keeps
# NaN, so a str/float mix raises TypeError in sorted(set(...))).
pool8 = pool7.copy()
pool8["sample_batch_name"] = pool8["sample_item_id"].map(
    lambda sid: LOUD if sid.startswith("L") else None)      # every quiet sample ungrouped
sel8 = SS.select_cover_samples(pool8, group_col="sample_batch_name",
                               k_min=2, k_max=8, min_gain=0.0)
m8 = sel8.attrs["selection"]
check("pool: a missing group value does not crash the sort",
      set(m8["coverage_by_group"]) == {LOUD, SS.UNGROUPED}, m8.get("coverage_by_group"))
check("pool: ungrouped samples are still selected and still covered",
      m8["picks_by_group"].get(SS.UNGROUPED, 0) == 3
      and np.isclose(m8["coverage_by_group"][SS.UNGROUPED], 1.0), m8)
check("pool: the group column on the selected rows is all strings",
      all(isinstance(g, str) for g in sel8["sample_batch_name"]),
      sel8["sample_batch_name"].tolist())


# ---------------------------------------------------------------------------
# THE RESIDUAL STAGE: residual_universe (what the cover left behind, bright
# somewhere, unexplained) + select_residual_cover (where to assign it)
# ---------------------------------------------------------------------------
def make_batch_h(spec: dict, *, minutes: int = 10):
    """spec: sample_id -> {m/z: height}; samples stamped `minutes` apart."""
    rows = []
    for i, (sid, mzh) in enumerate(spec.items()):
        t = T0 + pd.Timedelta(minutes=minutes * i)
        for mz, h in mzh.items():
            rows.append(dict(sample_item_id=sid, sample_item_name=str(t),
                             datetime_utc=t, mz=float(mz), height=float(h)))
    return pd.DataFrame(rows)


_bgh = {m: 500.0 for m in bg}                # 20 background bins at 500 cps (= every edge)
_blk = {m: 500.0 for m in range(200, 220)}   # 20 bins the cover's file holds
_rspec = {"c0": {**_bgh, **_blk}, "c1": {**_bgh, **_blk},
          "u0": {**_bgh, 400: 500.0, 401: 500.0},   # an uncovered pair at 1x the edge (dim)
          "u1": {**_bgh, 400: 500.0, 401: 500.0},
          # 500 is bright in z1 (10x its edge), 502 bright in z2; 501 dim everywhere
          # (1.2x); each bright bin sits at 20 % of its maximum in the other file
          "z1": {**_bgh, 500: 5000.0, 501: 600.0, 502: 1000.0},
          "z2": {**_bgh, 500: 1000.0, 501: 600.0, 502: 5000.0}}
_rpk = make_batch_h(_rspec)
_rb = SS.residual_universe(_rpk, assigned=["c0"])
_rm = _rb.attrs["residual"]
# (no S/N column: the brightness is the labelled edge multiple, sampling.brightness)
check("residual universe: the bright units (S/N >= 5 somewhere) bright in no assigned file",
      _rb["bin_mz"].round(0).tolist() == [500.0, 502.0], _rb["bin_mz"].tolist())
check("residual universe: the funnel (the rule's universe = 2 bright units, none held, 2 targeted)",
      _rm["n_universe"] == 2 and _rm["n_held"] == 0 and _rm["n_uncovered"] == 2 and _rm["n_below_floor"] == 0
      and _rm["n_explained"] == 0 and _rm["n_residual"] == 2 and _rm["n_present_only"] == 0, _rm)
check("residual universe: per unit -- prevalence, maximum, its S/N, where it is brightest, its class",
      _rb["prevalence"].tolist() == [2, 2] and _rb["max_cps"].tolist() == [5000.0, 5000.0]
      and _rb["max_sn"].tolist() == [10.0, 10.0] and _rb["n_bright"].tolist() == [1, 1]
      and _rb["klass"].tolist() == [SS.RULE_SINGLE] * 2 and _rb["single_spectrum"].all()
      and _rb["sample_at_max"].tolist() == ["z1", "z2"], _rb.to_dict("records"))
check("residual universe: the floor and the median edge are recorded",
      _rm["min_sn"] == 5.0 and _rm["min_cps"] is None and _rm["edge_median_cps"] == 500.0
      and _rm["tol_ppm"] == SS.BATCH_TOL_PPM and _rm["by_class"][SS.RULE_SINGLE] == 2, _rm)
check("residual universe: the per-sample edge comes back for the caller's gate (plain dict)",
      isinstance(_rb.attrs["edge_cps"], dict)
      and [_rb.attrs["edge_cps"][k] for k in ("c0", "z1")] == [500.0, 500.0],
      _rb.attrs["edge_cps"])
check("residual universe: the frame survives pandas' attrs comparison (round / concat)",
      len(_rb.round(2)) == 2 and len(pd.concat([_rb, _rb.copy()])) == 4)
# (b) a bin the whole-batch stamp explains is not re-targeted
_stamped = (_rpk["mz"] == 500).to_numpy()            # every peak of bin 500 carries a stamp
_rb2 = SS.residual_universe(_rpk, assigned=["c0"], stamped=_stamped)
check("residual universe: a stamped bin is explained, not targeted (500 out, 502 stays)",
      _rb2["bin_mz"].round(0).tolist() == [502.0] and _rb2.attrs["residual"]["n_explained"] == 1
      and _rb2.attrs["residual"]["n_residual"] == 1, _rb2.attrs["residual"])
try:
    SS.residual_universe(_rpk, assigned=["c0"], stamped=_stamped[:-1])
    check("residual universe: a stamp mask of the wrong length is refused", False, "no error")
except ValueError:
    check("residual universe: a stamp mask of the wrong length is refused", True)
# (c) the rule's S/N, and an absolute floor on top
_rb3 = SS.residual_universe(_rpk, assigned=["c0"], min_sn=1.1, min_cps=700.0)
check("residual universe: an absolute floor on top of the S/N (700 cps drops the 600-cps 501)",
      _rb3["bin_mz"].round(0).tolist() == [500.0, 502.0]
      and _rb3.attrs["residual"]["n_below_floor"] == 1 and _rb3.attrs["residual"]["n_universe"] == 3
      and list(_rb3.attrs["not_targeted"].values()) == [SS.REASON_MIN_CPS], _rb3.attrs["residual"])
_rb4 = SS.residual_universe(_rpk, assigned=["c0"], min_cps=6000.0)
check("residual universe: a 6000 cps floor drops every target, each named",
      len(_rb4) == 0 and _rb4.attrs["residual"]["n_below_floor"] == 2
      and "bin_mz" in _rb4.columns and len(_rb4.attrs["not_targeted"]) == 2, _rb4.attrs["residual"])
_rb5 = SS.residual_universe(_rpk, assigned=["c0"], min_sn=1.1)
check("residual universe: a S/N 1.1 rule admits the S/N 1.2 unit, still not the S/N 1 pair",
      _rb5["bin_mz"].round(0).tolist() == [500.0, 501.0, 502.0], _rb5["bin_mz"].tolist())
# (a) HELD means bright in an assigned file; nothing assigned -> the whole bright universe
check("residual universe: every bright unit held -> nothing (assigned c0, z1, z2)",
      len(SS.residual_universe(_rpk, assigned=["c0", "z1", "z2"])) == 0)
check("residual universe: no assigned file -> the bright units of the whole universe",
      SS.residual_universe(_rpk, assigned=[])["bin_mz"].round(0).tolist() == [500.0, 502.0])
_rbp = SS.residual_universe(_rpk, assigned=["c0", "z2"])
check("residual universe: PRESENT in an assigned file below S/N 5 does not hold (500 at S/N 2 in z2)",
      _rbp["bin_mz"].round(0).tolist() == [500.0] and _rbp.attrs["residual"]["n_present_only"] == 1
      and _rbp.attrs["residual"]["n_held"] == 1, _rbp.attrs["residual"])
_rbs = SS.residual_universe(make_batch_h({"a": {100: 500.0, 101: 500.0},
                                          "b": {100: 500.0, 900: 9000.0}}), assigned=["a"])
check("residual universe: prevalence >= 1 -- a unit bright in ONE spectrum is a target, tagged single",
      _rbs["bin_mz"].round(0).tolist() == [900.0] and _rbs["single_spectrum"].tolist() == [True]
      and _rbs["klass"].tolist() == [SS.RULE_SINGLE], _rbs.to_dict("records"))
check("residual universe: a per-sample table is not per-peak -> empty, with the schema",
      len(SS.residual_universe(SS.sample_table(_rpk), assigned=["c0"])) == 0)

# ---- the residual cover ------------------------------------------------------
_rs = SS.select_residual_cover(_rpk, _rb)
_rsm = _rs.attrs["selection"]
check("residual cover: each bin is taken where it stands at >= 50 % of its maximum -> z1, z2",
      _rs["sample_item_id"].tolist() == ["z1", "z2"]
      and _rs["role"].tolist() == [SS.ROLE_RESIDUAL] * 2
      and _rs["pick"].tolist() == [1, 2] and _rs["bins_new"].tolist() == [1, 1]
      and np.isclose(_rs["coverage"].tolist(), [0.5, 1.0]).all(), _rs.to_dict("records"))
check("residual cover: the meta (method, k, n_bins, coverage 1.0, stop exhausted)",
      _rsm["method"] == "residual-cover" and _rsm["k"] == 2 and _rsm["n_bins"] == 2
      and _rsm["n_samples"] == 6 and np.isclose(_rsm["achieved_coverage"], 1.0)
      and _rsm["stop_reason"] == SS.STOP_EXHAUSTED and _rsm["frac_of_max"] == 0.5
      and _rsm["k_max"] is None and _rsm["min_sn"] == 5.0 and _rsm["n_unassignable"] == 0
      and _rsm["n_single_spectrum_only_picks"] == 2, _rsm)
_bin_of = _rb.set_index("bin")["bin_mz"].round(0)
check("residual cover: covered_by maps each bin to the pick that carries it",
      {int(_bin_of[b]): s for b, s in _rs.attrs["covered_by"].items()} == {500: "z1", 502: "z2"},
      _rs.attrs["covered_by"])
check("residual cover: the same table shape as the presence cover",
      list(_rs.columns) == list(SS.select_cover_samples(_rpk, k_min=1, min_gain=0.5).columns),
      list(_rs.columns))
_rs2 = SS.select_residual_cover(_rpk, _rb, frac_of_max=0.2)
check("residual cover: a lower frac_of_max still needs S/N 5 in the spectrum (502 is S/N 2 in z1)",
      _rs2["sample_item_id"].tolist() == ["z1", "z2"], _rs2.to_dict("records"))
_rs2b = SS.select_residual_cover(_rpk, _rb, frac_of_max=0.2, min_sn=1.5)
check("residual cover: at S/N 1.5 and 20 % of the maximum one sample carries both (z1)",
      _rs2b["sample_item_id"].tolist() == ["z1"] and _rs2b["bins_new"].tolist() == [2]
      and _rs2b.attrs["selection"]["stop_reason"] == SS.STOP_EXHAUSTED, _rs2b.to_dict("records"))
_rs3 = SS.select_residual_cover(_rpk, _rb, k_max=1)
check("residual cover: a k_max=1 cap binds -- the rejected gain, the target it left out, a warning",
      _rs3["sample_item_id"].tolist() == ["z1"]
      and _rs3.attrs["selection"]["stop_reason"] == SS.STOP_KMAX
      and np.isclose(_rs3.attrs["selection"]["next_gain"], 0.5)
      and _rs3.attrs["selection"]["n_left_by_cap"] == 1 and len(_rs3.attrs["left_by_cap"]) == 1
      and "does not hold" in SS.residual_cap_warning(_rs3.attrs["selection"])
      and np.isclose(_rs3.attrs["selection"]["achieved_coverage"], 0.5), _rs3.attrs["selection"])
_rs4 = SS.select_residual_cover(_rpk, _rb, min_height={"z1": 6000.0})
check("residual cover: a sample below its own gate counts for nothing (z1 gated -> z2 alone)",
      _rs4["sample_item_id"].tolist() == ["z2"]
      and np.isclose(_rs4.attrs["selection"]["achieved_coverage"], 0.5)
      and _rs4.attrs["selection"]["n_unassignable"] == 1      # 500 is bright only in z1, which the gate refuses
      and _rs4.attrs["selection"]["stop_reason"] == SS.STOP_EXHAUSTED, _rs4.to_dict("records"))
_rs5 = SS.select_residual_cover(_rpk, _rb.iloc[:0])
check("residual cover: no bins -> no picks, stop 'empty', the schema still there",
      len(_rs5) == 0 and _rs5.attrs["selection"]["stop_reason"] == SS.STOP_EMPTY
      and {"role", "pick", "bins_new", "coverage"} <= set(_rs5.columns)
      and _rs5.attrs["covered_by"] == {}, _rs5.attrs["selection"])
_shuf = _rpk.sample(frac=1, random_state=5).reset_index(drop=True)
check("residual stage: shuffled input rows -> the identical universe and picks",
      SS.residual_universe(_shuf, assigned=["c0"])["bin_mz"].tolist() == _rb["bin_mz"].tolist()
      and SS.select_residual_cover(_shuf, _rb)["sample_item_id"].tolist() == ["z1", "z2"])
# tie-break: two samples equally bright on the same bins -> the smaller id
_tie = make_batch_h({"c0": {**_bgh, **_blk}, "c1": {**_bgh, **_blk},
                     "y2": {**_bgh, 600: 4000.0}, "y1": {**_bgh, 600: 4000.0}})
_tb = SS.residual_universe(_tie, assigned=["c0"])
check("residual cover: equal samples resolve to the smallest sample_item_id",
      SS.select_residual_cover(_tie, _tb)["sample_item_id"].tolist() == ["y1"])
_desc = SS.describe_residual(_rsm, _rm)
# ---- sidelobe tiers -----------------------------------------------------------
# A saturating parent at 300.0 (1.0-1.5e6 cps, present in the cover file c0 too, so
# its bin is covered) with a satellite 5 mDa above it at a LOCKED 0.5 % of its
# height (a ringing sidelobe) and an ion 8 mDa above it whose height varies on its
# own (independent); 24 samples hold all three. Then a parent at 400.0 with two
# satellites in only 3 samples (q0..q2): too few pairs to test the ratio, but the
# static rule holds where they peak -> suspects, covered LAST.
_par, _slob, _ind = 300.0, 300.005, 300.008
_tspec = {"c0": {**_bgh, _par: 1.0e6, 400.0: 1.0e6}}
for _i in range(24):
    _ph = 1.0e6 * (1 + 0.5 * (_i % 4) / 3)
    _tspec[f"p{_i:02d}"] = {**_bgh, _par: _ph, _slob: 0.005 * _ph,
                            _ind: 2000.0 + 5000.0 * (_i % 3)}
for _i in range(3):
    _tspec[f"q{_i}"] = {**_bgh, 400.0: 1.0e6, 400.003: 4000.0, 400.007: 4000.0}
_tpk = make_batch_h(_tspec)
_tb = SS.residual_universe(_tpk, assigned=["c0"])
_tm = _tb.attrs["residual"]
_sl = pd.DataFrame(_tb.attrs["sidelobes"])
check("tiers: the ratio-locked satellite is a confirmed sidelobe -> dropped, counted, listed",
      _tm["n_sidelobe"] == 1 and len(_sl) == 1 and round(float(_sl["bin_mz"][0]), 3) == 300.005
      and _sl["tier"][0] == SS.TIER_SIDELOBE and round(float(_sl["sidelobe_of"][0]), 3) == 300.0
      and _sl["n_pairs"][0] == 24 and _sl["ratio_cv"][0] < 0.08,
      (_tm, _sl.to_dict("records")))
check("tiers: the independent ion next to the same parent is clean, its ratio recorded as varying",
      _tb["bin_mz"].round(3).tolist() == [300.008, 400.003, 400.007]
      and _tb["tier"].tolist() == [SS.TIER_CLEAN, SS.TIER_SUSPECT, SS.TIER_SUSPECT]
      and round(float(_tb["sidelobe_of"][0]), 3) == 300.0 and _tb["n_pairs"][0] == 24
      and _tb["ratio_cv"][0] > 0.08, _tb.to_dict("records"))
check("tiers: the static-rule satellites with too few pairs are suspects (kept), counted",
      _tm["n_suspect"] == 2 and _tm["n_residual"] == 3
      and _tb["n_pairs"].tolist()[1:] == [3, 3] and _tb["ratio_cv"].isna().tolist()[1:] == [True, True]
      and _tb["sidelobe_of"].round(1).tolist()[1:] == [400.0, 400.0], _tb.to_dict("records"))
# the case that motivated the guard: a sidelobe 1.5 mDa from a 584 kcps parent at
# m/z 100 (bins there are only ~0.6 mDa wide, so the two ARE distinct bins), seen
# in 3 samples -> too few pairs, static rule holds where it peaks -> suspect
_near = {"c0": {**_bgh, 100.0757: 15600.0}}
for _i in range(30):                                  # the parent's median stays 15.6 kcps
    _near[f"m{_i:02d}"] = {**_bgh, 100.0757: 15600.0}
for _i in range(3):                                   # ... it saturates only in these
    _near[f"n{_i}"] = {**_bgh, 100.0757: 5.84e5, 100.0772: 4023.0}
_nb = SS.residual_universe(make_batch_h(_near), assigned=["c0"])
check("tiers: a parent 1.5 mDa away that saturates only where the sidelobe is -> suspect (the 100.0772 case)",
      _nb["bin_mz"].round(4).tolist() == [100.0772] and _nb["tier"].tolist() == [SS.TIER_SUSPECT]
      and round(float(_nb["sidelobe_of"][0]), 4) == 100.0757 and _nb["n_pairs"][0] == 3
      and _nb.attrs["residual"]["n_suspect"] == 1, _nb.to_dict("records"))
_tsel = SS.select_residual_cover(_tpk, _tb)
check("tiers: the cover takes the sample adding a CLEAN bin before the one adding two suspects",
      _tsel["sample_item_id"].tolist() == ["p01", "q0"] and _tsel["bins_new"].tolist() == [1, 2]
      and _tsel["coverage"].tolist() == [0.3333, 1.0]
      and _tsel.attrs["selection"]["stop_reason"] == SS.STOP_EXHAUSTED, _tsel.to_dict("records"))
_tsel1 = SS.select_residual_cover(_tpk, _tb, k_max=1)
check("tiers: with k_max=1 the budget goes to the clean bin, the suspects are the rejected gain",
      _tsel1["sample_item_id"].tolist() == ["p01"]
      and _tsel1.attrs["selection"]["stop_reason"] == SS.STOP_KMAX
      and _tsel1.attrs["selection"]["next_gain"] == 0.6667, _tsel1.attrs["selection"])
check("tiers: a bins table without a tier column is all clean (plain greedy: q0's 2 bins first)",
      SS.select_residual_cover(_tpk, _tb.drop(columns=["tier"]))["sample_item_id"].tolist()
      == ["q0", "p01"])
check("tiers: no saturating neighbour -> every target clean, nothing dropped, cv not measurable",
      _rb["tier"].tolist() == [SS.TIER_CLEAN] * 2 and _rm["n_sidelobe"] == 0 and _rm["n_suspect"] == 0
      and _rb["sidelobe_of"].isna().all() and _rb.attrs["sidelobes"] == [], _rb.to_dict("records"))
check("describe_residual: names the dropped sidelobes and the suspects",
      "1 dropped as confirmed sidelobes" in SS.describe_residual(_tsel.attrs["selection"], _tm)
      and "2 static-rule sidelobe suspect(s), covered last" in SS.describe_residual(_tsel.attrs["selection"], _tm),
      SS.describe_residual(_tsel.attrs["selection"], _tm))
check("describe_residual: one line with the funnel and the cover",
      "2 of 2 bright units" in _desc and "2 sample(s)" in _desc
      and "stop=exhausted" in _desc, _desc)
check("residual constants: the switch is on, the rule's S/N 5, half of the maximum, no cap (D5)",
      SS.RESIDUAL_DEFAULT is True and SS.BRIGHT_SN == 5.0
      and SS.RESIDUAL_FRAC_OF_MAX == 0.5 and SS.RESIDUAL_K_MAX is None and SS.EDGE_Q == 0.01)


def test_all():
    assert FAIL == 0, f"{FAIL} checks failed"


if __name__ == "__main__":
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
