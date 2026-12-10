"""The unassigned record (contract 2, compact row only).

One row per CONSIDERED trace of the final stamp that the merged ledger does not explain: the
peaks with no stamped role (the stamped series' "unassigned" population, plus those a
non-analyte rule labelled in the origin columns), joined into traces at half a FWHM by
`budget_ts.traces`. Considered = S/N >= 5 in at least one spectrum. Traces below that get a
count in the header, no row.

Each row says, per test family, what happened, in the closed result set (passed / failed /
not testable / not run / measured) with one why_code from the closed vocabulary
(`why_codes`). Every outcome is READ from what the batch already wrote: the per-file ledgers
(pass1_outcome, blocked_by, blocked_reading, alternatives; joined to the trace's peaks, see THE LEDGER
JOIN below),
tables/unidentified.csv, nonanalyte_ions.csv, r3_withdrawals.csv, r3_solvent_clusters.csv,
pool15n.csv, unassigned_traces.csv, and the stamp itself. Nothing is re-assigned or re-judged.
A family whose outcome no table records for the trace reads `not run` with why_code
`table_absent` (no producing table, or no row of it for this trace).

The only thing computed here is the series-link FIELD (link only): the
ledger ions of the stamp whose m/z differs from the trace by a library step within the pair
tolerance (q95 of the batch's own true pairs; fewer than 30 true pairs: `not run`,
`too_few_true_pairs`). It names partner, step and n_partners. No composition, no gate, no row.

THE LEDGER JOIN. A per-file ledger row belongs to a trace when it is one of the trace's stamped
peaks. Every ledger is read as the BATCH reads it (`targeted.merge_view`): a targeted file's rows
outside its merge scope are 'unsearched' with no reading, so they are no evidence for any family
(neither a failed nor a passed search). A file counts in a trace's n_files_outside_merge_scope only
when every row of the trace in that file is out of scope (a file with an in-scope row of the trace
is evidence and is not counted); the header gives the (trace, file) pairs
(n_trace_files_outside_merge_scope_not_evidence) and the distinct files.
A ledger that carries peak_id, on a series that carries it too (a single-batch run), is joined
exactly on (sample, peak_id). Any other ledger with an m/z column (a pooled run trims its series to a
few columns, peak_id not among them) is joined on (sample, m/z within LEDGER_JOIN_PPM). The rule
assumes what the batch guarantees: the ledger row and the stamped peak are the same centroid on the
same corrected axis, so a true match is exact to float precision, and LEDGER_JOIN_PPM sits far below
the spacing of two peaks an Orbitrap resolves and far above float noise. Ambiguity is never evidence:
a ledger row within the tolerance of two stamped peaks of its spectrum (any role), or a stamped peak
within the tolerance of rows of two different ledger lines (two peak ids of one file; without peak
ids, two m/z values further apart than FLOAT_NOISE_PPM), joins nothing; both are counted in the header
(join.ledger). A ledger on another axis is refused whole, so it gives no false join: when more than
MISS_SHARE_MAX of its rows sit just off a stamped peak (none within the tolerance, one within
AXIS_PROBE_PPM: what a small shift does), or when fewer than MATCH_SHARE_MIN of its rows match a
stamped peak at all (what a large shift does). A row with no stamped peak near is a peak the stamp
does not hold (a window the series lacks for that spectrum): counted (n_rows_no_stamped_peak), no
argument against the axis while most rows still match.
A ledger that cannot be joined (no role column, no peak_id and no m/z, axes disagree) is named with
its reason in the header (files_not_joined); a trace with no joined row and a peak in such a file reads
"not joined ..." in formula_search_join and not_held_reason (with the count of joined spectra that
hold its peak without a row), formula search `not run` with why `none`: the closed vocabulary has no
token for it, and the table exists. Never `never_searched`.
Ledger rows with role `unsearched` carry no reading. A trace whose joined rows are all such says why
per file where the ledger records it: "targeted file: outside its search windows" (targeted, not
in_target: `targeted.finalize`), "targeted file: read outside its merge scope", else "not searched: no
reason recorded"; counted in n_files_unsearched and the header.

Writes tables/unassigned_record.csv and tables/unassigned_record.json (header: counts, the
below-S/N-5 count, which sources were present, the series pair tolerance, the ledger join). Never
touches the stamp, the merged ledger, a tier or a level. `rebuild` (also `python -m
peaky.batch.unassigned_record RUN_DIR OUT_DIR [--allow-missing-tables]`) rebuilds the record of a
finished run from its own files into another folder, without re-running the assignment; it refuses a
folder whose tables/ lacks what the run's own record was built from.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from peaky.batch import budget_ts as BT
from peaky.batch import colcodes as CC
from peaky.batch import why_codes as W

__version__ = "0.3.0"  # written into its record (version): 0.3.0 the ledger join without peak_id

SN_CONSIDERED = 5.0
JOIN_FWHM = 0.5                 # a table row belongs to a trace within half a FWHM of its span
JOIN_PPM_FALLBACK = 3.0
LEDGER_JOIN_PPM = 0.1           # ledger row <-> stamped peak without peak_id: same spectrum, same centroid
MISS_SHARE_MAX = 0.10           # a ledger whose rows sit just off a stamped peak above this share is not joined
AXIS_PROBE_PPM = 5.0            # "just off": no stamped peak within the tolerance, one within this
#: a ledger is its spectrum's own peak list and the stamp holds that spectrum's peaks, so on one axis
#: nearly every row matches; a window the stamp lacks removes a part, never most. On another axis a
#: row matches only where it happens to fall on a different peak, a small minority. Below half: refused
MATCH_SHARE_MIN = 0.5
FLOAT_NOISE_PPM = 1e-6          # two ledger m/z values closer than this are one line (float noise)
MIN_TRUE_PAIRS = 30             # the series-link design
STEPS_EVEN = {"CH2": {"C": 1, "H": 2}, "O": {"O": 1}, "CH2O": {"C": 1, "H": 2, "O": 1},
              "C2H4O": {"C": 2, "H": 4, "O": 1}, "H2": {"H": 2}, "H2O": {"H": 2, "O": 1},
              "CO": {"C": 1, "O": 1}, "CO2": {"C": 1, "O": 2}, "C2H2O": {"C": 2, "H": 2, "O": 1}}
STEPS_ODD = {"H": {"H": 1}, "OH": {"O": 1, "H": 1}, "HO2": {"H": 1, "O": 2}, "CH3": {"C": 1, "H": 3}}
FAMILIES = ("formula_search", "later_passes", "isotope_lines", "own_lines", "nonanalyte", "crowding",
            "isotope_line_withdrawal", "solvent_cluster", "pool_15N", "covariation", "series_link", "blend")
ALWAYS_NOT_RUN = ("own_lines", "blend")     # no producer exists today
REVIEWER_TESTS = ("ms2", "own_line_higher_sn", "cross_mode")   # never run by the batch
BOUND_SIGMA = 3.0               # the in-span mass window: 3 x the run's sigma (Orbitrap)
SOURCES = ("unidentified", "nonanalyte_ions", "r3_withdrawals", "r3_solvent_clusters", "pool15n",
           "unassigned_traces", "trace_neighbours", "r3_trace_isotope_lines")   # the last two: optional
NEIGHBOUR_COLS = ("crowded", "crowd_mz", "crowd_ratio", "nb_mz", "nb_ratio", "nb_side", "shift_toward_ppm",
                  "mass_disturbed")
#: the per-file ledger columns the record reads (READ_COLS) and the targeted-run columns its batch view needs
READ_COLS = ("peak_id", "mz", "role", "pass1_outcome", "blocked_by", "blocked_reading", "alternatives")
LEDGER_COLS = READ_COLS + ("targeted", "in_target", "merge_scope")
COLUMNS = ["record_id", "mz", "mz_lo", "mz_hi", "n_peaks", "n_spectra", "presence", "h_median", "sn_max",
           "sn_median", "state", "nonanalyte_rule", "isotope_line_of", "dup_candidate_share",
           *NEIGHBOUR_COLS,
           "span_fwhm", "trace_searched", "not_held_reason", "formula_search_join", "n_assigned_spectra_present",
           "n_files_ledger", "n_files_unsearched", "n_files_outside_merge_scope", "file_roles", "n_file_rows_committed", "n_files_failed", "n_candidates_rejected",
           "best_rejected", "best_rejected_score", "best_rejected_ppm", "n_readings_inside_bound",
           "c13_count", "s34_line", "cl37_line", "covary_ion", "covary_r", "covary_n", "behaviour",
           "series_n_partners", "series_partner", "series_step", "series_step_parity", "series_delta_ppm"]
for _f in FAMILIES:
    COLUMNS += [f"t_{_f}", f"why_{_f}"]
COLUMNS += ["why_code", "tests_not_run", "all_definite"]


def _fmt(x: float) -> str:
    return f"{float(x):.6f}"


def _tol_da(mz: np.ndarray, resolution) -> np.ndarray:
    mz = np.asarray(mz, dtype=float)
    if resolution is not None:
        return JOIN_FWHM * (float(resolution.coef) * np.power(mz, float(resolution.exponent))
                            + float(getattr(resolution, "offset", 0.0) or 0.0))
    return mz * JOIN_PPM_FALLBACK * 1e-6


def _match(tr: pd.DataFrame, mz_rows: np.ndarray, resolution) -> list[np.ndarray]:
    """Per trace, the positions of `mz_rows` inside [mz_lo - tol, mz_hi + tol]."""
    mz_rows = np.asarray(mz_rows, dtype=float)
    o = np.argsort(mz_rows, kind="mergesort")
    srt = mz_rows[o]
    tol = _tol_da(tr["mz"].to_numpy(dtype=float), resolution)
    lo = np.searchsorted(srt, tr["mz_lo"].to_numpy(dtype=float) - tol, side="left")
    hi = np.searchsorted(srt, tr["mz_hi"].to_numpy(dtype=float) + tol, side="right")
    return [o[a:b] for a, b in zip(lo, hi)]


# ---- why_code of the ledger's own text ------------------------------------------------------

def why_of_pass1(text: str) -> str:
    """The token a per-file `pass1_outcome` text names."""
    t = str(text)
    if "no-grid" in t:
        return "nothing_enumerable"
    if "below-tau" in t:
        return "score_below_bar"
    if "context" in t:
        return "context_filter"
    if "unscored" in t:
        return "no_reading"
    return "chemistry_rule"


def why_of_blocked(text: str) -> str:
    """The token a per-file `blocked_by` text names."""
    t = str(text)
    if t.startswith("not admitted"):
        return "not_admitted"
    if "no candidate" in t:
        return "nothing_enumerable"
    if "isotopologue gate" in t:
        return "contradicted_isotopologue_of_other"
    if "mass-gate" in t or "z=" in t or re.search(r"ppm [-+]?\d", t):
        return "mass_gate"
    if t.startswith(("iso_gate:", "own_line:")):
        return "contradicted_required_line_absent" if re.search(r"\bno (\S+ )?(line|partner)", t) else "between_bars"
    if "isotope audit" in t:
        return "contradicted_carbon_count"
    if t.startswith("released"):
        return "no_reading"
    if "score" in t:
        return "score_below_bar"
    if "deferred" in t:
        return "between_bars"
    if "context" in t or t.startswith("labeled:"):
        return "context_filter"
    return "chemistry_rule"


_BEST = re.compile(r"best (\S+) (\[[^\]]+\][+-]?\.?)")
_RAW = re.compile(r"raw ([-\d.]+)")
_BLOCKED = re.compile(r"^(?P<key>\S+ \[[^\]]+\][+-]?\.?)(?P<ion> \([^)]*\))?(, score (?P<score>[-\d.]+))?"
                      r"(, ppm (?P<ppm>[-+\d.]+))?")
# a measured test outranks a declared rule, which outranks 'nothing to test', when files tie
_PRIORITY = {g: i for i, g in enumerate((1, 3, 2, 4, 6, 5))}


def mode_token(tokens) -> str:
    """The most frequent token; ties go to the measured test (group 1, then 3, 2, 4)."""
    c = pd.Series(list(tokens)).value_counts()
    return sorted(c.index, key=lambda t: (-int(c[t]), _PRIORITY[W.group(t)], t))[0]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def candidates(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per (file, rejected reading): key 'neutral [adduct]', display, score, ppm, gate.
    From blocked_reading / blocked_by and the pass-1 best reading."""
    out = []
    for r in rows.to_dict("records"):
        br, bb = r.get("blocked_reading"), r.get("blocked_by")
        if isinstance(br, str) and br.strip():
            m = _BLOCKED.match(br.strip())
            if m:
                out.append({"sid": r["sid"], "key": m["key"], "disp": m["key"] + (m["ion"] or ""),
                            "score": _num(m["score"]), "ppm": _num(m["ppm"]), "gate": str(bb)})
        p1 = r.get("pass1_outcome")
        if isinstance(p1, str):
            m = _BEST.search(p1)
            if m:
                k = f"{m.group(1)} {m.group(2)}"
                sc = _RAW.search(p1)
                out.append({"sid": r["sid"], "key": k, "disp": k, "score": _num(sc.group(1)) if sc else np.nan,
                            "ppm": np.nan, "gate": "pass 1 " + p1.split(":")[0].split()[-1]})
    return pd.DataFrame(out, columns=["sid", "key", "disp", "score", "ppm", "gate"])


def best_rejected(cand: pd.DataFrame, bound_ppm: float | None):
    """(text, score, ppm, n_inside_bound): the highest-scoring rejected reading (then smallest |ppm|),
    grouped by reading, with its score range and the files that name it."""
    if not len(cand):
        return W.NONE, np.nan, np.nan, 0 if bound_ppm is not None else W.NONE
    m_files = cand["sid"].nunique()
    g = []
    for k, d in cand.groupby("key"):
        sc = d["score"].dropna()
        top = d.loc[d["score"].fillna(-np.inf).idxmax()] if len(sc) else d.iloc[0]
        ppm = d["ppm"].dropna()
        ppm_best = top["ppm"] if np.isfinite(_num(top["ppm"])) else (ppm.iloc[ppm.abs().argmin()] if len(ppm) else np.nan)
        disp = max(d["disp"], key=len)
        g.append({"key": k, "disp": disp, "hi": sc.max() if len(sc) else np.nan, "lo": sc.min() if len(sc) else np.nan,
                  "ppm": ppm_best, "gate": re.sub(r"[-+]?\d+(\.\d+)?", "#", str(top["gate"])),
                  "n": d["sid"].nunique()})
    g = pd.DataFrame(g)
    g["_s"] = g["hi"].fillna(-np.inf)
    g["_p"] = g["ppm"].abs().fillna(np.inf)
    g = g.sort_values(["_s", "_p", "key"], ascending=[False, True, True]).reset_index(drop=True)
    b = g.iloc[0]
    sc = ("score n/a" if not np.isfinite(b["hi"]) else
          f"score {b['hi']:.2f}" if b["lo"] == b["hi"] else f"score {b['lo']:.2f}-{b['hi']:.2f}")
    pp = f"ppm {b['ppm']:+.2f}" if np.isfinite(b["ppm"]) else "ppm n/a"
    text = f"{b['disp']}, {sc}, {pp}, gate {b['gate']}, {int(b['n'])} of {m_files} files"
    inside = int((g["ppm"].abs() <= bound_ppm).sum()) if bound_ppm is not None else W.NONE
    return text, (round(float(b["hi"]), 3) if np.isfinite(b["hi"]) else np.nan), \
        (round(float(b["ppm"]), 3) if np.isfinite(b["ppm"]) else np.nan), inside


def _readings(rows: pd.DataFrame) -> set[str]:
    """Every reading the ledger rows name as tried and not committed: blocked readings, the
    pass-1 best reading, and the alternatives of unexplained rows."""
    out: set[str] = set()
    for v in rows.get("blocked_reading", pd.Series(dtype=object)).dropna():
        out.add(str(v).split(" (")[0].strip())
    for v in rows.get("pass1_outcome", pd.Series(dtype=object)).dropna():
        m = _BEST.search(str(v))
        if m:
            out.add(f"{m.group(1)} {m.group(2)}")
    if "alternatives" in rows.columns:
        un = rows[rows["role"].astype(object) != "M0"] if "role" in rows.columns else rows
        for v in un["alternatives"].dropna():
            try:
                for a in json.loads(v):
                    if a.get("formula"):
                        out.add(f"{a['formula']} {a.get('adduct')}")
            except (ValueError, TypeError, AttributeError):
                continue
    out.discard("")
    return out


# ---- series-link fields (link only) ---------------------------------------------------------

def _ledger_ions(ts: pd.DataFrame) -> pd.DataFrame:
    role = pd.Series(CC.object_array(ts["role"]), index=ts.index, dtype=object)
    k = (role == "M0") & ts["ion_formula"].notna()
    if not k.any():
        return pd.DataFrame(columns=["ion", "obs", "theory"])
    d = pd.DataFrame({"ion": ts.loc[k, "ion_formula"].astype(str),
                      "obs": pd.to_numeric(ts.loc[k, "mz"], errors="coerce"),
                      "theory": pd.to_numeric(ts.loc[k, "ion_mz"], errors="coerce")
                      if "ion_mz" in ts.columns else np.nan})
    return d.groupby("ion").agg(obs=("obs", "median"), theory=("theory", "median")).reset_index()


def _key(counts: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in counts.items() if v))


def series_tolerance(ions: pd.DataFrame) -> tuple[float | None, int]:
    """(pair tolerance in ppm, n true pairs): q95 of |observed - theoretical difference| over the
    pairs of ledger ions whose formulas differ by exactly one library step."""
    from peaky.chem.chemistry import parse_formula
    if not len(ions) or ions["theory"].isna().all():
        return None, 0
    cnt = [parse_formula(i) for i in ions["ion"]]
    by_key = {_key(c): j for j, c in enumerate(cnt)}
    obs, th = ions["obs"].to_numpy(float), ions["theory"].to_numpy(float)
    res = []
    for st in list(STEPS_EVEN.values()) + list(STEPS_ODD.values()):
        for j, c in enumerate(cnt):
            up = dict(c)
            for el, n in st.items():
                up[el] = up.get(el, 0) + n
            b = by_key.get(_key(up))
            if b is not None and np.isfinite(th[b]) and np.isfinite(th[j]):
                res.append(abs((obs[b] - obs[j]) - (th[b] - th[j])) / obs[b] * 1e6)
    if len(res) < MIN_TRUE_PAIRS:
        return None, len(res)
    return float(np.quantile(res, 0.95)), len(res)


def series_links(tr: pd.DataFrame, ions: pd.DataFrame, tol_ppm: float) -> pd.DataFrame:
    """Per trace: n_partners, nearest partner, step (+X: trace = partner + X), parity, delta ppm."""
    from peaky.chem.chemistry import neutral_mass
    n = len(tr)
    out = pd.DataFrame({"series_n_partners": np.zeros(n, int), "series_partner": W.NONE,
                        "series_step": W.NONE, "series_step_parity": W.NONE, "series_delta_ppm": np.nan})
    if not n or not len(ions):
        return out
    mt = tr["mz"].to_numpy(float)
    mo = ions["obs"].to_numpy(float)
    names = ions["ion"].to_numpy(object)
    d = mt[:, None] - mo[None, :]
    partners = np.zeros((n, len(mo)), bool)
    best = np.full(n, np.inf)
    for parity, steps in (("even", STEPS_EVEN), ("odd", STEPS_ODD)):
        for name, st in steps.items():
            s = neutral_mass(st)
            for sign in (1, -1):
                r = np.abs(d - sign * s) / mt[:, None] * 1e6
                hit = r <= tol_ppm
                if not hit.any():
                    continue
                partners |= hit
                rm = np.where(hit, r, np.inf)
                j = rm.argmin(axis=1)
                v = rm[np.arange(n), j]
                better = v < best
                for i in np.flatnonzero(better):
                    best[i] = v[i]
                    out.at[i, "series_partner"] = names[j[i]]
                    out.at[i, "series_step"] = ("+" if sign > 0 else "-") + name
                    out.at[i, "series_step_parity"] = parity
                    dd = (d[i, j[i]] - sign * s) / mt[i] * 1e6
                    out.at[i, "series_delta_ppm"] = round(float(dd), 4)
    out["series_n_partners"] = partners.sum(axis=1)
    return out


# ---- the ledger join (module note, THE LEDGER JOIN) -----------------------------------------

def _flag(led: pd.DataFrame, col: str, default: bool) -> np.ndarray:
    if col not in led.columns:
        return np.full(len(led), default, dtype=bool)
    from peaky.assignment import ledger as LG
    return led[col].map(LG._truthy).to_numpy(dtype=bool)


def batch_view(led: pd.DataFrame) -> pd.DataFrame:
    """A per-file ledger as the BATCH reads it (`targeted.merge_view`: a targeted file's rows outside
    its merge scope become 'unsearched' with no reading), the record's columns only, with two flags
    from the file's own ledger: `_oos` a row that read something outside the merge scope (not
    evidence; counted), `_win` an unsearched row of a targeted file outside its search windows."""
    from peaky.assignment import targeted as TG
    raw = led["role"].astype(object).to_numpy()
    v = TG.merge_view(led)
    out = v[[c for c in READ_COLS if c in v.columns]].copy()
    vr = out["role"].astype(object).to_numpy()
    out["_oos"] = (vr == "unsearched") & (raw != "unsearched")
    # an unsearched row is no reading: the view keeps `pass1_outcome` (not an assignment column) on the
    # rows it moves out of scope, so the record clears what it reads as a reading there itself
    u = vr == "unsearched"
    if u.any():
        for c in ("pass1_outcome", "blocked_by", "blocked_reading", "alternatives"):
            if c in out.columns:
                out[c] = out[c].astype(object)
                out.loc[u, c] = None
    out["_win"] = (raw == "unsearched") & _flag(led, TG.TAGGED_COL, False) & ~_flag(led, TG.TARGET_COL, True)
    return out


def _how(led, series_pid: bool) -> tuple[str | None, str | None]:
    """(join method of one ledger, why it cannot be joined)."""
    if led is None:
        return None, "no ledger table"
    if "role" not in led.columns:
        return None, "the ledger has no role column"
    if series_pid and "peak_id" in led.columns:
        return "peak_id", None
    if "mz" in led.columns:
        return "mz", None
    return None, ("the ledger has neither peak_id nor mz" if series_pid
                  else "the series has no peak_id and the ledger no mz column")


def _ledger_spectra(sidcol: pd.Series, klist: list, block: int = 1 << 20) -> tuple[np.ndarray, np.ndarray]:
    """(row positions of the series in the spectra that have a ledger, the index of each one's sample in
    `klist`), read block by block: no temporary of the series' full length (a whole-column take of a
    string column can copy all of it), only the subset's."""
    keys, names = set(klist), pd.Index(klist)
    idx, code = [], []
    for a in range(0, len(sidcol), block):
        blk = sidcol.iloc[a:a + block]
        m = np.asarray(blk.isin(keys), dtype=bool)
        if not m.any() and blk.dtype != object and not isinstance(blk.dtype, pd.StringDtype):
            blk = blk.astype(str)                                    # non-text ids (an int column)
            m = np.asarray(blk.isin(keys), dtype=bool)
        if m.any():
            idx.append(a + np.flatnonzero(m))
            code.append(names.get_indexer(CC.text_array(blk[m])))
    if not idx:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(idx), np.concatenate(code).astype(np.int64)


def _take_text(col: pd.Series, positions: np.ndarray, block: int = 1 << 20) -> np.ndarray:
    """``col`` at `positions` as text (object array), block by block (see `_ledger_spectra`)."""
    out = np.empty(len(positions), dtype=object)
    o = np.argsort(positions, kind="mergesort")
    srt = positions[o]
    for a in range(0, len(col), block):
        lo, hi = np.searchsorted(srt, a), np.searchsorted(srt, a + block)
        if hi > lo:
            out[o[lo:hi]] = CC.text_array(col.iloc[a:a + block].iloc[srt[lo:hi] - a])
    return out


_AMB_KEYS = ("n_rows_no_stamped_peak", "n_rows_no_stamped_peak_near", "n_rows_ambiguous_ledger_row", "n_stamped_peaks_ambiguous",
             "n_rows_ambiguous_stamped_peak", "n_rows_on_peak_outside_record")


def join_ledgers(ts: pd.DataFrame, pos: np.ndarray, tid: np.ndarray, keep_ids, ledgers: dict
                 ) -> tuple[dict, dict, dict, dict]:
    """(trace -> its ledger rows (batch view), trace -> n ledger spectra holding a peak of it,
    trace -> n of those whose ledger could not be joined, join info).

    Per ledger: exact on (sample, peak_id) when both the series and the ledger carry peak_id, else on
    (sample, m/z within LEDGER_JOIN_PPM of one stamped peak) with the ambiguity rule of the module
    note; a ledger whose rows mostly match no stamped peak (> MISS_SHARE_MAX) is not joined (its axis
    disagrees with the series'). Only the stamped peaks of spectra that have a ledger are read, and
    each ledger is matched on its numbers first: the batch view (and every text column) is taken of
    the rows on a record trace only. Nothing is skipped without a count: the info names each ledger
    not joined and why."""
    klist = [str(k) for k in ledgers]
    idx, code = _ledger_spectra(ts["sample_item_id"], klist)     # stamped peaks (any role) of the ledger spectra
    inl = np.zeros(len(ts), dtype=bool)
    inl[idx] = True
    # the record's trace peaks inside the ledger spectra, as positions in the subset
    m_in = inl[pos]
    del inl
    pos_in, tid_in = pos[m_in], tid[m_in]
    k_in = np.isin(tid_in, keep_ids)
    pos_in, tid_in = pos_in[k_in], tid_in[k_in]
    loc_in = np.searchsorted(idx, pos_in)
    pp = pd.DataFrame({"code": code[loc_in], "trace": tid_in})
    n_present = pp.groupby("trace")["code"].nunique().to_dict()
    series_pid = "peak_id" in ts.columns
    trace_sub = np.full(len(idx), -1, dtype=np.int64)
    trace_sub[loc_in] = tid_in
    s_mz = pd.to_numeric(ts["mz"].iloc[idx], errors="coerce").to_numpy(dtype=float)
    o = np.lexsort((s_mz, code))                       # the ledger spectra's stamped peaks by (sample, m/z)
    s_code, s_mz, s_pos = code[o], s_mz[o], o
    pid_of: dict = {}
    if series_pid and len(loc_in):
        pids = _take_text(ts["peak_id"], idx[loc_in])
        for c, p_, t_ in zip(code[loc_in], pids, tid_in):
            pid_of.setdefault(int(c), {})[str(p_)] = int(t_)
    info: dict = {"n_files": len(ledgers), "tol_ppm": LEDGER_JOIN_PPM, "miss_share_max": MISS_SHARE_MAX,
                  "axis_probe_ppm": AXIS_PROBE_PPM}
    amb = dict.fromkeys(_AMB_KEYS, 0)
    max_off = None
    not_joined: dict[str, str] = {}
    used = set()
    parts, n_row = [], 0
    for f, (sid, led) in enumerate(ledgers.items()):
        sid = str(sid)
        how, why = _how(led, series_pid)
        start, n_row = n_row, n_row + (len(led) if led is not None else 0)
        if how is None:
            not_joined[sid] = why
            continue
        if how == "peak_id":
            tr = pd.Series(led["peak_id"].astype(str).to_numpy()).map(pid_of.get(f, {}))
            tr = tr.fillna(-1).to_numpy(dtype=np.int64)
        else:
            a, b = np.searchsorted(s_code, f, side="left"), np.searchsorted(s_code, f, side="right")
            tr, a_f, off, n_miss, n_fin, n_hit = _match_mz(led, s_mz[a:b], s_pos[a:b], trace_sub)
            if n_fin and n_miss / n_fin > MISS_SHARE_MAX:
                not_joined[sid] = (f"ledger and series m/z disagree: {n_miss} of {n_fin} ledger rows lie off a "
                                   f"stamped peak by {LEDGER_JOIN_PPM:g}-{AXIS_PROBE_PPM:g} ppm")
                continue
            if n_fin and n_hit / n_fin < MATCH_SHARE_MIN:     # refused whole: no row of it joins (no false join)
                not_joined[sid] = (f"too few of its rows match a stamped peak: {n_hit} of {n_fin} within "
                                   f"{LEDGER_JOIN_PPM:g} ppm (ledger and series m/z disagree)")
                continue
            for k in _AMB_KEYS:
                amb[k] += a_f[k]
            if off is not None:
                max_off = off if max_off is None else max(max_off, off)
        used.add(how)
        keep = np.flatnonzero(tr >= 0)
        if not len(keep):
            continue
        v = batch_view(led.iloc[keep])
        v["sid"], v["trace"], v["_row"] = sid, tr[keep], start + keep
        parts.append(v)
    info.update(amb, max_offset_ppm=max_off)
    methods = [m for m in ("peak_id", "mz") if m in used]
    info["method"] = "+".join(methods) if methods else "not joined"
    info["rule"] = {"peak_id": "exact (sample, peak_id)", "mz": f"same sample, m/z within {LEDGER_JOIN_PPM:g} ppm "
                    "of one stamped peak", "peak_id+mz": "exact (sample, peak_id); ledgers without peak_id: m/z"
                    }.get(info["method"], "none")
    info["files_not_joined"] = dict(sorted(not_joined.items()))
    info["n_files_not_joined"] = len(not_joined)
    if len(not_joined) == len(ledgers):
        info["method"] = "not joined"
        info["reason"] = "; ".join(sorted(set(not_joined.values()))) or "no ledger"
    L = (pd.concat(parts, ignore_index=True) if parts else
         pd.DataFrame(columns=[*READ_COLS, "_oos", "_win", "sid", "trace", "_row"]))
    L = L.sort_values("_row", kind="mergesort")
    info["n_ledger_rows"] = int(n_row)
    info["n_rows_joined"] = int(len(L))
    info["n_rows_unsearched_joined"] = int((L["role"].astype(object) == "unsearched").sum())
    info["n_rows_outside_merge_scope_joined"] = int(L["_oos"].astype(bool).sum())
    by_trace = {int(k): v.drop(columns=["_row"]).reset_index(drop=True) for k, v in L.groupby("trace")}
    bad = {i for i, k in enumerate(klist) if k in not_joined}
    n_unjoined = pp[pp["code"].isin(bad)].groupby("trace")["code"].nunique().to_dict() if bad else {}
    return by_trace, n_present, n_unjoined, info


def _match_mz(led: pd.DataFrame, s_mz: np.ndarray, s_pos: np.ndarray, trace_sub: np.ndarray):
    """One ledger against the stamped peaks of its spectrum (`s_mz` sorted, `s_pos` their subset
    positions): (per row the record trace it joins or -1, the ambiguity counts, the largest |offset|
    in ppm of a joined row, rows with an m/z just off a stamped peak (AXIS_PROBE_PPM), rows with an m/z,
    rows with a stamped peak within the tolerance)."""
    amb = dict.fromkeys(_AMB_KEYS, 0)
    m = pd.to_numeric(led["mz"], errors="coerce").to_numpy(dtype=float)
    tol = np.abs(m) * LEDGER_JOIN_PPM * 1e-6
    lo = np.searchsorted(s_mz, m - tol, side="left")
    hi = np.searchsorted(s_mz, m + tol, side="right")
    fin = np.isfinite(m)
    n = np.where(fin, hi - lo, 0)
    amb["n_rows_no_stamped_peak"] = int((n == 0).sum())
    amb["n_rows_ambiguous_ledger_row"] = int((n > 1).sum())
    # a miss with a stamped peak just off it is what a different mass axis makes; a miss with none near
    # is a peak the stamp does not hold (a window the series lacks), which says nothing about the axis
    probe = np.abs(m) * AXIS_PROBE_PPM * 1e-6
    near = (np.searchsorted(s_mz, m + probe, side="right") - np.searchsorted(s_mz, m - probe, side="left")) > 0
    n_near = int(((n == 0) & fin & near).sum())
    amb["n_rows_no_stamped_peak_near"] = n_near
    ok = n == 1
    hit = np.full(len(m), -1, dtype=np.int64)
    hit[ok] = lo[ok]
    # a stamped peak matched by rows of two different ledger lines joins none of them: two peak ids,
    # or (rows without peak ids) two m/z values further apart than float noise (FLOAT_NOISE_PPM)
    h = hit[ok]
    u, cnt = np.unique(h, return_counts=True)
    multi = u[cnt > 1]
    bad = []
    if len(multi):
        pid = (led["peak_id"].to_numpy(dtype=object) if "peak_id" in led.columns
               else np.full(len(m), None, dtype=object))
        for x in multi:
            r = np.flatnonzero(hit == x)
            ids = {str(p) for p in pid[r] if p is not None and not (isinstance(p, float) and np.isnan(p))
                   and p is not pd.NA}
            spread = (m[r].max() - m[r].min()) / m[r].max() * 1e6
            if len(ids) > 1 or (not ids and spread > FLOAT_NOISE_PPM):
                bad.append(x)
    if bad:
        in_bad = np.isin(hit, bad) & ok
        amb["n_stamped_peaks_ambiguous"] = len(bad)
        amb["n_rows_ambiguous_stamped_peak"] = int(in_bad.sum())
        ok &= ~in_bad
    max_off = float(np.max(np.abs(s_mz[lo[ok]] - m[ok]) / m[ok] * 1e6)) if ok.any() else None
    tr = np.full(len(m), -1, dtype=np.int64)
    tr[ok] = trace_sub[s_pos[lo[ok]]]
    amb["n_rows_on_peak_outside_record"] = int((ok & (tr < 0)).sum())     # an assigned / labelled-off / faint peak
    return tr, amb, max_off, n_near, int(fin.sum()), int((n >= 1).sum())


# ---- the table ------------------------------------------------------------------------------

def _set(rec: dict, fam: str, result: str, why: str):
    rec[f"t_{fam}"] = W.check_result(result)
    rec[f"why_{fam}"] = W.check(why)


def build(ts: pd.DataFrame, *, resolution=None, sources: dict | None = None,
          ledgers: dict | None = None, orbitrap: bool | None = None,
          sigma_ppm: float | None = None) -> tuple[pd.DataFrame, dict]:
    """(table, header) from the final stamp, the non-analyte / diagnostic tables (`sources`: name ->
    DataFrame or None) and the per-file ledgers (`ledgers`: sample_item_id -> DataFrame)."""
    from peaky.batch import ratiotest as RT
    sources = dict(sources or {})
    ledgers = ledgers or {}
    spec, hours = RT.spectrum_index(ts)
    role = ts["role"] if "role" in ts.columns else pd.Series(None, index=ts.index, dtype=object)
    mask = role.isna().to_numpy()
    tr = BT.traces(ts, spec, len(hours), resolution=resolution, mask=mask)
    pos, tid = tr.attrs["peaks"]
    sn = (pd.to_numeric(ts["signal_to_noise"], errors="coerce").to_numpy(float)[pos]
          if "signal_to_noise" in ts.columns else np.full(len(pos), np.nan))
    org = (CC.object_array(ts["origin"])[pos] if "origin" in ts.columns
           else np.full(len(pos), None, object))
    orule = (CC.object_array(ts["origin_rule"])[pos] if "origin_rule" in ts.columns
             else np.full(len(pos), None, object))
    dup = (ts["dup_candidate"].fillna(False).astype(bool).to_numpy()[pos] if "dup_candidate" in ts.columns
           else np.zeros(len(pos), bool))
    pk = pd.DataFrame({"trace": tid, "sn": sn, "lab": pd.notna(org), "rule": orule, "dup": dup})
    g = pk.groupby("trace").agg(sn_max=("sn", "max"), sn_median=("sn", "median"), lab=("lab", "mean"),
                                dup=("dup", "mean"))
    tr = tr.join(g, on="trace")
    has_sn = "signal_to_noise" in ts.columns
    considered = (tr["sn_max"] >= SN_CONSIDERED) if has_sn else pd.Series(True, index=tr.index)
    below = tr[~considered]
    keep_ids = tr.loc[considered, "trace"].to_numpy()
    tr = tr[considered].reset_index(drop=True)
    # the label rule of a labelled trace (its peaks' most common origin_rule)
    lab_rule = (pk[pk.lab & pk.trace.isin(keep_ids)].groupby("trace")["rule"]
                .agg(lambda x: x.astype(str).value_counts().index[0]))
    # per-file ledger rows on the trace's peaks (module note, THE LEDGER JOIN)
    led_by_trace: dict[int, pd.DataFrame] = {}
    n_assigned_present: dict = {}
    n_unjoined: dict = {}
    join_info: dict = {"method": "no ledgers", "n_files": 0}
    if ledgers:
        led_by_trace, n_assigned_present, n_unjoined, join_info = join_ledgers(ts, pos, tid, keep_ids, ledgers)
    not_joined = join_info["method"] == "not joined"
    why_unjoined = "; ".join(sorted(set(join_info.get("files_not_joined", {}).values())))
    join_text = {"peak_id": "exact (sample, peak_id)", "mz": f"m/z within {LEDGER_JOIN_PPM:g} ppm",
                 "peak_id+mz": f"exact (sample, peak_id); m/z within {LEDGER_JOIN_PPM:g} ppm for ledgers without "
                 "peak_id", "no ledgers": "no ledgers"}.get(join_info["method"],
                                                            f"not joined: {join_info.get('reason', '')}")
    unsearched_rows: list[int] = []
    oos_files: set = set()
    # table matches
    def rows_of(name, col, fallback=None):
        t = sources.get(name)
        if t is None:
            return None, None
        if col not in t.columns and fallback is None:
            return t, [np.zeros(0, int)] * len(tr)
        m = pd.to_numeric(t[col], errors="coerce") if col in t.columns else pd.Series(np.nan, index=t.index)
        if fallback is not None and fallback in t.columns:
            m = m.fillna(pd.to_numeric(t[fallback], errors="coerce"))
        t = t.assign(_mz=m.to_numpy()).dropna(subset=["_mz"]).reset_index(drop=True)
        return t, _match(tr, t["_mz"].to_numpy(), resolution)
    un_t, un_m = rows_of("unidentified", "mz_corrected", fallback="mz")
    na_t, na_m = rows_of("nonanalyte_ions", "mz_obs")
    wd_t, wd_m = rows_of("r3_withdrawals", "mz")
    sv_t, sv_m = rows_of("r3_solvent_clusters", "mz")
    pl_t, pl_m = rows_of("pool15n", "mz_y")
    ut_t, ut_m = rows_of("unassigned_traces", "mz")
    nb_t, nb_m = rows_of("trace_neighbours", "mz")
    il_t, il_m = rows_of("r3_trace_isotope_lines", "mz")
    # series fields
    am = sources.get("r3_after_merge")
    unlabelled = isinstance(am, dict) and bool(am.get("ran")) and "pool15n" not in am
    ions = _ledger_ions(ts)
    tol_ppm, n_true = series_tolerance(ions)
    links = series_links(tr, ions, tol_ppm) if (tol_ppm is not None and orbitrap is not False) else None
    recs = []
    for i, t in tr.iterrows():
        rec = {c: W.NONE for c in COLUMNS}
        rec.update({"record_id": f"{_fmt(t.mz_lo)}-{_fmt(t.mz_hi)}", "mz": round(float(t.mz), 6),
                    "mz_lo": round(float(t.mz_lo), 6), "mz_hi": round(float(t.mz_hi), 6),
                    "n_peaks": int(t.n_peaks), "n_spectra": int(t.n_spectra),
                    "presence": round(float(t.presence), 4), "h_median": round(float(t.h_med), 3),
                    "sn_max": round(float(t.sn_max), 2) if np.isfinite(t.sn_max) else np.nan,
                    "sn_median": round(float(t.sn_median), 2) if np.isfinite(t.sn_median) else np.nan,
                    "dup_candidate_share": round(float(t.dup), 4)})
        labelled = float(t.lab) > 0.5
        rec["state"] = "nonanalyte" if labelled else "unassigned"
        rec["nonanalyte_rule"] = str(lab_rule.get(t.trace, W.NONE)) if labelled else W.NONE
        # a trace-level isotope-line record (r3_trace_isotope_lines.csv, when the table exists)
        if il_t is not None and len(il_m[i]):
            il = il_t.iloc[il_m[i]]
            il = il[il["result"].astype(str) == W.PASSED] if "result" in il.columns else il.iloc[0:0]
            if len(il):
                r0 = il.iloc[0]
                par = r0.get("parent_ion")
                if pd.isna(par) or str(par).strip().lower() in ("", "none", "nan"):
                    pm = _num(r0.get("parent_mz"))
                    par = f"m/z {pm:.6f}" if np.isfinite(pm) else "unknown parent"
                rec["isotope_line_of"] = str(par)
                if not labelled:           # a line of an analyte trace stays out of the non-analyte class
                    rec["state"] = "isotope_line"
        # formula search and later passes (per-file ledgers)
        L = led_by_trace.get(int(t.trace))
        rec["span_fwhm"] = round(float((t.mz_hi - t.mz_lo) / (2 * _tol_da(np.array([t.mz]), resolution)[0])), 3)
        rec["n_assigned_spectra_present"] = int(n_assigned_present.get(t.trace, 0)) if ledgers else W.NONE
        rec["n_files_ledger"] = int(L["sid"].nunique()) if L is not None else 0
        roles = L["role"].astype(object).fillna("none") if (L is not None and "role" in L.columns) else pd.Series(dtype=object)
        rec["n_files_unsearched"] = int(L.loc[roles == "unsearched", "sid"].nunique()) if L is not None else 0
        n_unj = int(n_unjoined.get(t.trace, 0))
        rec["formula_search_join"] = (join_text if not n_unj else
                                      f"{join_text}; not joined in {n_unj} spectra ({why_unjoined})")
        # files where the trace's peak was read only outside a targeted file's merge scope: not evidence
        if L is not None and len(L):
            fs = L.assign(_u=(roles == "unsearched").to_numpy(), _o=L["_oos"].astype(bool),
                          _w=L["_win"].astype(bool)).groupby("sid")[["_u", "_o", "_w"]].agg(["all", "any"])
            only_u = fs[("_u", "all")]
            _oo = only_u & fs[("_o", "any")]      # every row of the trace in the file out of scope (or unsearched)
            rec["n_files_outside_merge_scope"] = int(_oo.sum())
            oos_files.update(fs.index[_oo.to_numpy()])
        else:
            fs, only_u = None, None
            rec["n_files_outside_merge_scope"] = 0
        rec["file_roles"] = (";".join(f"{k}:{v}" for k, v in L.assign(_r=roles).groupby("_r")["sid"].nunique()
                                      .sort_index().items()) if L is not None else W.NONE)
        committed = L.loc[roles == "M0", "sid"].nunique() if L is not None else 0
        rec["n_file_rows_committed"] = int((roles == "M0").sum())
        failed_files = (L.loc[L["pass1_outcome"].notna() | L.get("blocked_by", pd.Series(index=L.index)).notna(), "sid"]
                        .nunique() if (L is not None and "pass1_outcome" in L.columns) else 0)
        rec["n_files_failed"] = int(failed_files)
        rd = _readings(L) if L is not None else set()
        rec["n_candidates_rejected"] = len(rd)
        unjoined = L is None and (not_joined or n_unj > 0)     # the ledger could not be read for the trace
        rec["trace_searched"] = (L is not None) if (ledgers and not unjoined) else W.NONE
        if not ledgers:
            rec["not_held_reason"] = "table_absent"
        elif unjoined:
            if not_joined:
                rec["not_held_reason"] = f"not joined: {join_info['reason']}"
            else:       # some ledgers joined: say both counts, so no "never searched" hides behind the rest
                n_j = max(int(rec["n_assigned_spectra_present"] or 0) - n_unj, 0)
                rec["not_held_reason"] = (f"not joined in {n_unj} spectra ({why_unjoined}); "
                                          f"{n_j} joined spectra hold the peak with no ledger row")
            rec["formula_search_join"] = rec["not_held_reason"]
        elif L is not None and bool(only_u.all()):
            unsearched_rows.append(len(recs))
            w = int((fs[("_w", "all")]).sum())                       # outside a targeted file's search windows
            o = int((fs[("_o", "any")] & ~fs[("_w", "all")]).sum())  # a reading outside its merge scope
            n = int(len(fs)) - w - o
            rec["not_held_reason"] = "; ".join(x for x in (
                f"targeted file: outside its search windows ({w} files)" if w else "",
                f"targeted file: read outside its merge scope, not the batch's ({o} files)" if o else "",
                f"not searched: no reason recorded ({n} files)" if n else "") if x)
        elif L is not None:
            rec["not_held_reason"] = W.NONE
        elif rec["n_assigned_spectra_present"]:
            rec["not_held_reason"] = "peak_in_assigned_spectrum_without_ledger_row"
        else:
            rec["not_held_reason"] = "no_peak_in_any_assigned_spectrum"
        bound = BOUND_SIGMA * float(sigma_ppm) if sigma_ppm is not None and np.isfinite(_num(sigma_ppm)) else None
        if L is not None:
            txt, bsc, bppm, inside = best_rejected(candidates(L), bound)
            rec.update({"best_rejected": txt, "best_rejected_score": bsc, "best_rejected_ppm": bppm,
                        "n_readings_inside_bound": inside})
        if not ledgers:
            _set(rec, "formula_search", W.NOT_RUN, "table_absent")
            _set(rec, "later_passes", W.NOT_RUN, "table_absent")
        elif unjoined:  # the ledger exists but no row of it could be read for the trace: no closed token says
            _set(rec, "formula_search", W.NOT_RUN, W.NONE)     # so; formula_search_join holds the reason
            _set(rec, "later_passes", W.NOT_RUN, W.NONE)
        elif L is None:
            _set(rec, "formula_search", W.NOT_TESTABLE, "never_searched")
            _set(rec, "later_passes", W.NOT_TESTABLE, "never_searched")
        else:
            p1 = L["pass1_outcome"].dropna() if "pass1_outcome" in L.columns else pd.Series(dtype=object)
            if committed and committed >= failed_files:
                _set(rec, "formula_search", W.PASSED, W.NONE)        # most files committed; the merge lost it
            elif len(p1):
                _set(rec, "formula_search", W.FAILED, mode_token(why_of_pass1(x) for x in p1))
            else:
                _set(rec, "formula_search", W.NOT_TESTABLE, "no_reading")   # per-file roles in file_roles
            bb = L.dropna(subset=["blocked_by"]) if "blocked_by" in L.columns else L.iloc[0:0]
            if len(bb):
                _set(rec, "later_passes", W.FAILED, mode_token(why_of_blocked(x) for x in bb.blocked_by))
            else:
                _set(rec, "later_passes", W.NOT_TESTABLE, "no_reading")
        # isotope lines of the trace (unidentified.csv; measured, no reading judged)
        if un_t is None:
            _set(rec, "isotope_lines", W.NOT_RUN, "table_absent")
        elif not len(un_m[i]):      # the table covers lines bright and unexplained in an assigned file
            _set(rec, "isotope_lines", W.NOT_TESTABLE,
                 "never_searched" if rec["trace_searched"] is False else "line_below_noise")
        else:
            u = un_t.iloc[un_m[i]]
            u = u.loc[pd.to_numeric(u.get("h_max", pd.Series(0, index=u.index)), errors="coerce").idxmax()]
            for c in ("c13_count", "s34_line", "cl37_line"):
                v = u.get(c)
                rec[c] = v if pd.notna(v) else W.NONE
            if pd.notna(u.get("c13_count")) or any(pd.notna(u.get(c)) for c in ("s34_line", "cl37_line")):
                _set(rec, "isotope_lines", W.MEASURED, W.NONE)
            else:
                _set(rec, "isotope_lines", W.NOT_TESTABLE, "line_below_noise")
        _set(rec, "own_lines", W.NOT_RUN, "table_absent")
        # crowding / neighbour fields (trace_neighbours.csv, when the table exists)
        if nb_t is None or not len(nb_m[i]):
            _set(rec, "crowding", W.NOT_RUN, "table_absent")
        else:
            nb = nb_t.iloc[nb_m[i]]
            nb = nb.iloc[int(np.argmin(np.abs(pd.to_numeric(nb["mz"], errors="coerce").to_numpy() - t.mz)))]
            for c in NEIGHBOUR_COLS:
                if c in nb.index and pd.notna(nb[c]):
                    rec[c] = nb[c]
            _set(rec, "crowding", W.MEASURED, W.NONE)
        _set(rec, "blend", W.NOT_RUN, "table_absent")
        # non-analyte rules
        if labelled:
            _set(rec, "nonanalyte", W.PASSED, W.NONE)
        elif na_t is None:
            _set(rec, "nonanalyte", W.NOT_RUN, "table_absent")
        else:
            st = [str(s) for s in na_t.iloc[na_m[i]]["status"]] if len(na_m[i]) else []
            st = [s for s in st if not s.startswith(("absent", "already stamped", "reading kept"))]
            if any(s.startswith("labelled") for s in st):
                _set(rec, "nonanalyte", W.PASSED, W.NONE)
            elif any(("FAIL" in s or "not coherent" in s or "not at the" in s or "mirror" in s) for s in st):
                _set(rec, "nonanalyte", W.FAILED, "ratio_test_failed")
            elif any("untestable" in s for s in st):
                _set(rec, "nonanalyte", W.NOT_TESTABLE, "between_bars")
            elif any(s.startswith("rule off") for s in st):
                _set(rec, "nonanalyte", W.NOT_RUN, "gate_rejected")
            elif st:
                _set(rec, "nonanalyte", W.NOT_TESTABLE, "between_bars")
            else:
                _set(rec, "nonanalyte", W.NOT_TESTABLE, "nothing_enumerable")
        # isotope-line withdrawal (tests committed readings only)
        if wd_t is None:
            _set(rec, "isotope_line_withdrawal", W.NOT_RUN, "table_absent")
        else:
            act = [str(a) for a in wd_t.iloc[wd_m[i]]["action"]] if len(wd_m[i]) else []
            if "withdraw" in act:
                _set(rec, "isotope_line_withdrawal", W.PASSED, W.NONE)
            elif any(a.startswith("note") for a in act):
                _set(rec, "isotope_line_withdrawal", W.NOT_TESTABLE, "between_bars")
            elif act:
                _set(rec, "isotope_line_withdrawal", W.FAILED, "ratio_test_failed")
            else:
                _set(rec, "isotope_line_withdrawal", W.NOT_TESTABLE, "no_reading")
        # plume-solvent cluster
        if sv_t is None:
            _set(rec, "solvent_cluster", W.NOT_RUN, "table_absent")
        else:
            st = [str(s) for s in sv_t.iloc[sv_m[i]]["status"]] if len(sv_m[i]) else []
            if any(s.startswith("supported") for s in st):
                _set(rec, "solvent_cluster", W.PASSED, W.NONE)
            elif any(s.startswith("refuted") for s in st):
                _set(rec, "solvent_cluster", W.FAILED, "ratio_test_failed")
            elif st:
                _set(rec, "solvent_cluster", W.NOT_TESTABLE, "too_few_spectra")
            else:
                _set(rec, "solvent_cluster", W.NOT_TESTABLE, "nothing_enumerable")
        # 15N pool
        if pl_t is None:
            _set(rec, "pool_15N", W.NOT_RUN, "unlabelled_run" if unlabelled else "table_absent")
        else:
            p = pl_t.iloc[pl_m[i]] if len(pl_m[i]) else pl_t.iloc[0:0]
            if len(p) and p.get("accepted", pd.Series(False, index=p.index)).astype(str).eq("True").any():
                _set(rec, "pool_15N", W.PASSED, W.NONE)
            elif len(p):
                _set(rec, "pool_15N", W.FAILED, "ratio_test_failed")
            else:
                _set(rec, "pool_15N", W.NOT_TESTABLE, "nothing_enumerable")
        # co-variation (unassigned_traces.csv: persistent unknown traces only)
        if ut_t is None:
            _set(rec, "covariation", W.NOT_RUN, "table_absent")
        elif not len(ut_m[i]):      # the table covers persistent traces (present in >= half the spectra)
            _set(rec, "covariation", W.NOT_TESTABLE, "too_few_spectra")
        else:
            u = ut_t.iloc[ut_m[i]]
            u = u.loc[pd.to_numeric(u["h_med"], errors="coerce").idxmax()] if "h_med" in u.columns else u.iloc[0]
            rec["behaviour"] = u.get("behaviour", W.NONE)
            if pd.notna(u.get("covary_ion")):
                rec.update({"covary_ion": u["covary_ion"], "covary_r": u.get("covary_r"),
                            "covary_n": int(u.get("covary_n", 0))})
                _set(rec, "covariation", W.MEASURED, W.NONE)
            else:
                _set(rec, "covariation", W.NOT_TESTABLE, "too_few_shared_spectra")
        # series-link fields
        if orbitrap is False:
            _set(rec, "series_link", W.NOT_RUN, "off_for_instrument_class")
            rec["series_n_partners"] = 0
        elif links is None:
            _set(rec, "series_link", W.NOT_RUN, "too_few_true_pairs")
            rec["series_n_partners"] = 0
        else:
            for c in ("series_n_partners", "series_partner", "series_step", "series_step_parity", "series_delta_ppm"):
                rec[c] = links.at[i, c]
            _set(rec, "series_link", W.MEASURED, W.NONE)
        # the main reason, the open tests
        if labelled:
            rec["why_code"] = W.NONE
        elif rec["t_formula_search"] == W.PASSED:
            rec["why_code"] = rec["why_later_passes"] if rec["t_later_passes"] == W.FAILED else "no_reading"
        elif rec["t_later_passes"] == W.FAILED:
            rec["why_code"] = rec["why_later_passes"]
        elif rec["t_formula_search"] == W.FAILED:
            rec["why_code"] = rec["why_formula_search"]
        elif rec["n_file_rows_committed"]:
            rec["why_code"] = "no_reading"
        elif rec["t_formula_search"] == W.NOT_RUN:
            rec["why_code"] = W.NONE if unjoined else "table_absent"     # not joined: formula_search_join
        elif L is not None:
            rec["why_code"] = "no_reading"          # searched; the files read it as artifact / isotope line
        else:
            rec["why_code"] = "never_searched"
        W.check(rec["why_code"])
        open_ = [f for f in FAMILIES if rec[f"t_{f}"] == W.NOT_RUN]
        rec["tests_not_run"] = ";".join(list(REVIEWER_TESTS) + open_)
        rec["all_definite"] = not open_
        recs.append(rec)
    out = pd.DataFrame(recs, columns=COLUMNS)
    header = {
        "contract": "unassigned record v3, compact row (minimal build)", "version": __version__,
        "n_rows": int(len(out)), "n_unassigned": int((out["state"] == "unassigned").sum()) if len(out) else 0,
        "n_nonanalyte": int((out["state"] == "nonanalyte").sum()) if len(out) else 0,
        "n_isotope_line": int((out["state"] == "isotope_line").sum()) if len(out) else 0,
        "instrument_class": {True: "orbitrap", False: "not_orbitrap"}.get(orbitrap, "unknown"),
        "bound": {"ppm": (BOUND_SIGMA * float(sigma_ppm) if sigma_ppm is not None and np.isfinite(_num(sigma_ppm))
                          else None), "rule": "3 x run sigma (no axis_bound.csv yet)"},
        "sn_considered": SN_CONSIDERED, "has_signal_to_noise": bool(has_sn),
        "n_below_sn5": int(len(below)), "why_below_sn5": "below_consideration",
        "h_median_sum_below_sn5": float(below["h_med"].sum()) if len(below) else 0.0,
        "families": list(FAMILIES), "always_not_run": list(ALWAYS_NOT_RUN), "reviewer_tests": list(REVIEWER_TESTS),
        "sources": {k: sources.get(k) is not None for k in SOURCES},
        "n_ledgers": int(len(ledgers)),
        "series": {"pair_tol_ppm": tol_ppm, "n_true_pairs": int(n_true), "min_true_pairs": MIN_TRUE_PAIRS,
                   "steps_even": list(STEPS_EVEN), "steps_odd": list(STEPS_ODD),
                   "note": "link fields only: no composition, no gate, no ledger row"},
        "join": {"fwhm": JOIN_FWHM, "ppm_fallback": JOIN_PPM_FALLBACK, "ledger": join_info},
        "n_rows_unsearched_only": len(unsearched_rows),
        # (trace, file) pairs where the trace was read only outside the file's merge scope, and the files
        "n_trace_files_outside_merge_scope_not_evidence": int(out["n_files_outside_merge_scope"].sum()) if len(out) else 0,
        "n_distinct_files_outside_merge_scope": len(oos_files),
        "n_rows_not_joined": int(out["not_held_reason"].astype(str).str.startswith("not joined").sum())
        if len(out) else 0,
    }
    return out, header


def _read(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_sources(tab_dir: str) -> dict:
    out = {k: _read(os.path.join(tab_dir, f"{k}.csv")) for k in SOURCES}
    f = os.path.join(tab_dir, "r3_after_merge.json")
    if os.path.exists(f):
        try:
            out["r3_after_merge"] = json.load(open(f))
        except ValueError:
            pass
    return out


def load_ledgers(per_file_dir: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(per_file_dir, "*_ledger.csv"))):
        sid = os.path.basename(f)[: -len("_ledger.csv")]
        out[sid] = pd.read_csv(f, low_memory=False, usecols=lambda c: c in LEDGER_COLS)
    return out


def write(tab_dir: str, ts: pd.DataFrame | None, resolution=None, *, orbitrap: bool | None = None,
          sigma_ppm: float | None = None, log=print, src_dir: str | None = None,
          extra_header: dict | None = None) -> dict:
    """Build from the run's own files (tables/ and per_file/ beside it; `src_dir`: the tables/ to
    read when it is not `tab_dir`) and write tables/unassigned_record.csv + .json into `tab_dir`.
    Reads `ts`, never modifies it."""
    if ts is None or not len(ts):
        return {"ran": False}
    src_dir = src_dir or tab_dir
    sources = load_sources(src_dir)
    ledgers = load_ledgers(os.path.join(os.path.dirname(os.path.abspath(src_dir)), "per_file"))
    out, header = build(ts, resolution=resolution, sources=sources, ledgers=ledgers, orbitrap=orbitrap,
                        sigma_ppm=sigma_ppm)
    header.update(extra_header or {})
    out.to_csv(os.path.join(tab_dir, "unassigned_record.csv"), index=False)
    with open(os.path.join(tab_dir, "unassigned_record.json"), "w") as fh:
        json.dump(header, fh, indent=1, default=str)
    j = header["join"]["ledger"]
    log(f"[unassigned_record] {header['n_rows']} considered traces without a ledger reading "
        f"({header['n_unassigned']} unassigned, {header['n_nonanalyte']} labelled non-analyte); "
        f"{header['n_below_sn5']} below S/N {SN_CONSIDERED:g} (count only) -> tables/unassigned_record.csv")
    log(f"[unassigned_record] ledger join: {j['method']}"
        + (f" ({j['reason']})" if j.get("reason") else "")
        + (f", {j.get('n_rows_joined', 0)} of {j.get('n_ledger_rows', 0)} ledger rows on a record trace"
           if j["method"] in ("peak_id", "mz") else "")
        + (f", ambiguous: {j['n_rows_ambiguous_ledger_row']} rows on two peaks, {j['n_stamped_peaks_ambiguous']} "
           f"peaks under two lines" if j["method"] == "mz" else "")
        + (f", {j['n_files_not_joined']} ledgers not joinable" if j.get("n_files_not_joined") else "")
        + f"; {header['n_rows_not_joined']} rows not joined, {header['n_rows_unsearched_only']} not searched for the batch, "
        f"{header['n_trace_files_outside_merge_scope_not_evidence']} trace-file readings outside a merge scope "
        f"({header['n_distinct_files_outside_merge_scope']} files; not evidence)")
    return dict(header, ran=True)


#: the stamped-series columns `build` reads (an offline rebuild loads only these)
SERIES_COLS = ("sample_item_id", "datetime_utc", "mz", "height", "signal_to_noise", "role", "origin", "origin_rule",
               "dup_candidate", "ion_formula", "ion_mz", "peak_id")


def rebuild_inputs(run_dir: str) -> dict:
    """{resolution, orbitrap, sigma_ppm, sources} of a finished run, from its own files: the width
    model and the instrument class from batch_summary.json, the run sigma from the record the run wrote
    (its bound / BOUND_SIGMA, exact) else batch_summary mass_scale.sigma_ppm (rounded)."""
    def _load(p):
        try:
            with open(p) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}
    bs = _load(os.path.join(run_dir, "batch_summary.json"))
    old = _load(os.path.join(run_dir, "tables", "unassigned_record.json"))
    src = {}
    sigma = None
    b = (old.get("bound") or {}).get("ppm") if isinstance(old.get("bound"), dict) else None
    if b is not None and np.isfinite(_num(b)):
        sigma, src["sigma_ppm"] = float(b) / BOUND_SIGMA, "the run's unassigned_record.json bound / 3"
    elif np.isfinite(_num((bs.get("mass_scale") or {}).get("sigma_ppm"))):
        sigma, src["sigma_ppm"] = float(bs["mass_scale"]["sigma_ppm"]), "batch_summary mass_scale.sigma_ppm"
    cls = (bs.get("unassigned_record") or {}).get("instrument_class") or old.get("instrument_class")
    if cls is None:
        cls = ((bs.get("evidence_levels") or {}).get("instrument") or {}).get("class")
        cls = {"orbitrap": "orbitrap"}.get(cls, "not_orbitrap") if cls is not None else None
    orbitrap = {"orbitrap": True, "not_orbitrap": False}.get(cls)
    res = None
    if bs.get("resolution"):
        try:
            from peaky.chem.resolution import Resolution
            r = bs["resolution"]
            res = Resolution.from_dict(r) if isinstance(r, dict) else Resolution.coerce(r)
        except Exception:  # noqa: BLE001 -- no width model: the ppm fallback, said in the header
            res = None
    src["resolution"] = "batch_summary resolution" if res is not None else "none (ppm fallback)"
    return {"resolution": res, "orbitrap": orbitrap, "sigma_ppm": sigma, "instrument_class": cls or "unknown",
            "sources": src}


class MissingTables(ValueError):
    """The run folder lacks the tables its own record was built from (see `missing_tables`)."""


def missing_tables(run_dir: str) -> list[str]:
    """What a rebuild of `run_dir` would read without: the sources the run's own record header says it
    had and tables/ lacks, or the header itself. A folder that holds a run's series and ledgers but not
    its non-analyte tables (a per-group sibling folder of a pool) would else give a record of `table_absent`
    rows under that folder's name."""
    f = os.path.join(run_dir, "tables", "unassigned_record.json")
    try:
        with open(f) as fh:
            had = json.load(fh).get("sources")
    except (OSError, ValueError):
        return ["tables/unassigned_record.json (the run's own record header, which names its sources)"]
    if not isinstance(had, dict):
        return ["the sources of tables/unassigned_record.json"]
    return [f"tables/{k}.csv" for k, v in had.items() if v and not os.path.exists(os.path.join(run_dir, "tables", f"{k}.csv"))]


def rebuild(run_dir: str, out_dir: str, log=print, *, allow_missing_tables: bool = False) -> dict:
    """Rebuild the record of a finished run folder from its own files (per_file/_batch_ts.parquet, its
    per-file ledgers, tables/, batch_summary.json) into `out_dir`/tables/, without re-running the
    assignment. Reads the run folder, never writes into it (`out_dir` must be another folder). Refuses
    (MissingTables) a folder whose tables/ lacks what the run's own record was built from, unless
    `allow_missing_tables`; the header then lists what was missing."""
    import pyarrow.parquet as pq
    run_dir, out_dir = os.path.abspath(run_dir), os.path.abspath(out_dir)
    if os.path.commonpath([out_dir, run_dir]) == run_dir:
        raise ValueError("rebuild writes into another folder, never into the run folder or below it")
    gone = missing_tables(run_dir)
    if gone and not allow_missing_tables:
        raise MissingTables(f"{run_dir} lacks {', '.join(gone)}: a rebuild would read the families of those tables "
                            "as table_absent. Rebuild the folder that holds the run's tables, or pass "
                            "--allow-missing-tables (allow_missing_tables=True) to build without them.")
    ts_path = os.path.join(run_dir, "per_file", "_batch_ts.parquet")
    names = pq.read_schema(ts_path).names
    ts = pd.read_parquet(ts_path, columns=[c for c in SERIES_COLS if c in names])
    inp = rebuild_inputs(run_dir)
    tab = os.path.join(out_dir, "tables")
    os.makedirs(tab, exist_ok=True)
    extra = {"rebuilt_from": {"run": os.path.basename(run_dir), "by": f"unassigned_record {__version__} rebuild",
                              "inputs": {"sigma_ppm": inp["sigma_ppm"], "instrument_class": inp["instrument_class"],
                                         "resolution": None if inp["resolution"] is None else
                                         {k: getattr(inp["resolution"], k, None) for k in ("coef", "exponent", "offset")},
                                         "from": inp["sources"]},
                              "missing_tables": gone}}
    return write(tab, ts, inp["resolution"], orbitrap=inp["orbitrap"], sigma_ppm=inp["sigma_ppm"], log=log,
                 src_dir=os.path.join(run_dir, "tables"), extra_header=extra)


def write_failure(tab_dir: str, error: BaseException) -> None:
    """Leave the failure in tables/unassigned_record.json (read into batch_summary by `status`)."""
    with open(os.path.join(tab_dir, "unassigned_record.json"), "w") as fh:
        json.dump({"ran": False, "error": f"{type(error).__name__}: {error}", "version": __version__}, fh, indent=1)


def status(tab_dir: str) -> dict:
    """The batch_summary entry: {ran, n_rows, n_unassigned, n_below_sn5} or {ran: False, error / reason}."""
    f = os.path.join(tab_dir, "unassigned_record.json")
    if os.environ.get("PEAKY_UNASSIGNED_RECORD", "1") == "0":
        return {"ran": False, "reason": "off (PEAKY_UNASSIGNED_RECORD=0)"}
    if not os.path.exists(f):
        return {"ran": False, "reason": "not written"}
    try:
        h = json.load(open(f))
    except ValueError as e:
        return {"ran": False, "error": f"unreadable header: {e}"}
    if "error" in h:
        return {"ran": False, "error": h["error"]}
    return {"ran": True, **{k: h.get(k) for k in ("n_rows", "n_unassigned", "n_nonanalyte", "n_isotope_line",
                                                   "n_below_sn5", "instrument_class")}}


if __name__ == "__main__":      # python -m peaky.batch.unassigned_record RUN_DIR OUT_DIR [--allow-missing-tables]
    import argparse
    ap = argparse.ArgumentParser(prog="python -m peaky.batch.unassigned_record",
                                 description="Rebuild RUN_DIR's tables/unassigned_record.csv + .json into OUT_DIR/tables/.")
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--allow-missing-tables", action="store_true",
                    help="build although RUN_DIR/tables lacks sources the run's own record was built from")
    args = ap.parse_args()
    try:
        rebuild(args.run_dir, args.out_dir, allow_missing_tables=args.allow_missing_tables)
    except MissingTables as e:
        ap.exit(2, f"error: {e}\n")
