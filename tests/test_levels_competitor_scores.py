"""The level record names the competitors a 5a row keeps AND their scores, beside the count.

'competitors left (N)' is the internal pass's why (decide.inpass_level), printed in the evidence text and in
anchor_why; the names are in `competitors_left` (parsed by levels.ms2 and levels.axis: its format is unchanged).
The new record column `competitors_scored` lists every competitor left, in the `competitors_left` order, as
'<neutral> <adduct> (<kind>, <ppm> ppm, ion_score <s>)': the competitor row's ppm (a mass reading at the pooled
m/z, an engine alternative at its best-scoring alternative when that one is in window, else at the first in-window
alternative of the file whose id sorts first) and the engine's best ion_score over every per-file alternative of
that ion ('ion_score n/a' where no alternative of that ion carries one, or an isoline). ion_score is the engine's
match score, labelled so: it is no isotope evidence. Each number names the file it comes from where the competitor
rows carry it (`ion_score_file`, `ppm_file`, appended to competitors.COMP_COLUMNS beside `ion_score`): one file when
one alternative gave both, else each its own. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.assignment.levels import competitors as CP
from peaky.assignment.levels import decide as DC
from peaky.assignment.levels import ms2 as MS2
from peaky.assignment.levels import routes as RT
from peaky.assignment.levels import scale as SC
from tests.test_levels_decide import ACID, _level, _prepared

ROWKEY = (ACID["neutral_formula"], "[M+NO3]-")
ROW = dict(ACID, adduct="[M+NO3]-")


def _with_scores(S, scored):
    """The competitor rows of ``S`` with ``ppm`` / ``ion_score`` / ``kind`` set per competitor name."""
    cm = S.comps.copy()
    if "ion_score" not in cm.columns:
        cm["ion_score"] = np.nan
    for name, (kind, ppm, score) in scored.items():
        m = cm["competitor"] == name
        cm.loc[m, "kind"] = kind
        cm.loc[m, "ppm"] = ppm
        cm.loc[m, "ion_score"] = score
    S.comps = cm
    return S


COMPS = [(*ROWKEY, "C9H12O5", "[M+NO3]-", "left"), (*ROWKEY, "C8H8N2O5", "[M+NO3]-", "left"),
         (*ROWKEY, "C11H20O3", "[M+NO3]-", "excluded")]
SCORES = {"C9H12O5 [M+NO3]-": ("alt", -0.42, 0.812), "C8H8N2O5 [M+NO3]-": ("mass", 0.31, np.nan),
          "C11H20O3 [M+NO3]-": ("alt", 0.05, 0.9)}


def _rec():
    S = _with_scores(_prepared([ROW], comps=COMPS), SCORES)
    return _level(S).iloc[0]


def test_the_columns():
    assert CP.COMP_COLUMNS[-4:-1] == ("ion_score", "ion_score_file", "ppm_file")  # appended (then alias_readings)
    assert "competitors_scored" in DC.RECORD_COLUMNS
    assert "competitors_scored" not in SC.COLUMNS               # a record column, not a ledger column


def test_a_5a_row_writes_its_competitors_and_their_scores():
    r = _rec()
    assert r.evidence_level == "5a"
    assert r.competitors_scored == ("C9H12O5 [M+NO3]- (alt, -0.42 ppm, ion_score 0.812); "
                                    "C8H8N2O5 [M+NO3]- (mass, +0.31 ppm, ion_score n/a)")


def test_the_existing_texts_are_unchanged():
    """The count stays in the why (evidence, anchor_why); `competitors_left` keeps its 'N A; N A' format, which
    levels.ms2 and levels.axis parse."""
    r = _rec()
    assert r.evidence.startswith("5a · competitors left (2) · ion: 3 competitor(s); isotopes exclude 1; 2 left")
    assert r.competitors_left == "C9H12O5 [M+NO3]-; C8H8N2O5 [M+NO3]-"
    assert r.would_lift == "competitors left: C9H12O5 [M+NO3]-; C8H8N2O5 [M+NO3]-"
    assert RT.anchor_why(r.inpass_level, r.inpass_why) == "competitors left (2)"
    assert [nm for nm, _k in MS2._competitor_keys(r.competitors_left)] == ["C9H12O5 [M+NO3]-", "C8H8N2O5 [M+NO3]-"]


def test_an_excluded_competitor_is_not_written():
    assert "C11H20O3" not in _rec().competitors_scored


def test_a_row_with_none_left_writes_nothing():
    S = _with_scores(_prepared([ROW], comps=[COMPS[2]]), SCORES)
    r = _level(S).iloc[0]
    assert r.evidence_level != "5a" and r.competitors_scored == ""


def test_an_isoline_or_a_missing_ppm_reads_n_a():
    S = _with_scores(_prepared([ROW], comps=COMPS[:1]), {"C9H12O5 [M+NO3]-": ("isoline", np.nan, np.nan)})
    assert _level(S).iloc[0].competitors_scored == "C9H12O5 [M+NO3]- (isoline, ppm n/a, ion_score n/a)"


def test_frames_without_a_score_column_still_level():
    """A competitor frame written before the column (a relevel of an older run) reads every score as n/a."""
    S = _prepared([ROW], comps=COMPS[:1])
    S.comps = S.comps.drop(columns=[c for c in ("ion_score",) if c in S.comps.columns])
    r = _level(S).iloc[0]
    assert r.competitors_scored == "C9H12O5 [M+NO3]- (mass, +0.10 ppm, ion_score n/a)"


# --------------------------------------------------------------------------- pass A / pass B carry the score
def test_pass_a_and_b_carry_the_engine_s_best_score_over_the_files():
    from tests.test_levels_orbi_carry import ABOVE, MU, MU2, TWO, _ctx, _pair
    ctx = _ctx(mus=TWO)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.71), False, "f1"),
            (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU2, ion_score=0.84), False, "f2"),
            (dict(formula="C12H24O2", adduct="[M-H]-", ppm=MU), False, "f1")]          # no score recorded
    pr = _pair(ctx, ABOVE[0], alts)
    pairs = {pr["key"]: pr}
    q1 = CP._q1_serial(ctx, pairs, 1)
    by_name = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}
    assert by_name["C11H20O3 [M-H]-"]["score"] == pytest.approx(0.84)
    assert by_name["C11H20O3 [M-H]-"]["score_file"] == "f2" and by_name["C11H20O3 [M-H]-"]["ppm_file"] == "f2"
    assert by_name["C12H24O2 [M-H]-"]["score"] is None
    facts = pd.DataFrame([dict(neutral_formula=ABOVE[0], adduct="[M-H]-", ion_only=False, lead=False)])
    _rows, comps = CP.pass_b(ctx, facts, pairs, q1)
    got = comps.set_index("competitor")["ion_score"]
    assert got["C11H20O3 [M-H]-"] == pytest.approx(0.84)
    assert pd.isna(got["C12H24O2 [M-H]-"])
    mass = comps[comps["kind"].astype(str).str.startswith("mass")]
    assert mass["ion_score"].isna().all()


# --------------------------------------------------------------------------- the same alternative or two files
def test_the_written_ppm_and_score_name_their_files():
    """The ppm and the ion_score of one competitor: one alternative gave both -> one file named; two alternatives ->
    each number with its own file; a mass reading's ppm is at the pooled m/z, its score's file is named."""
    one = dict(name="C9H12O5 [M+NO3]-", kind="alt", ppm=-0.42, score=0.812, file="f1", pfile="f1")
    assert DC.scored_text(one) == "C9H12O5 [M+NO3]- (alt, -0.42 ppm, ion_score 0.812, file f1)"
    two = dict(one, score=0.84, file="f2")
    assert DC.scored_text(two) == "C9H12O5 [M+NO3]- (alt, -0.42 ppm in file f1, ion_score 0.840 in file f2)"
    mass = dict(one, kind="mass", ppm=0.31, score=0.84, file="f2", pfile="")
    assert DC.scored_text(mass) == "C9H12O5 [M+NO3]- (mass, +0.31 ppm, ion_score 0.840 from file f2)"
    nof = dict(one, file="", pfile="")
    assert DC.scored_text(nof) == "C9H12O5 [M+NO3]- (alt, -0.42 ppm, ion_score 0.812)"
    assert DC.scored_text(dict(one, score=None)) == "C9H12O5 [M+NO3]- (alt, -0.42 ppm in file f1, ion_score n/a)"


def test_the_record_carries_the_files_of_the_competitor_rows():
    S = _with_scores(_prepared([ROW], comps=COMPS), SCORES)
    S.comps["ion_score_file"] = ["f2", "", "f1"]
    S.comps["ppm_file"] = ["f1", "", "f1"]
    r = _level(S).iloc[0]
    assert r.competitors_scored == ("C9H12O5 [M+NO3]- (alt, -0.42 ppm in file f1, ion_score 0.812 in file f2); "
                                    "C8H8N2O5 [M+NO3]- (mass, +0.31 ppm, ion_score n/a)")


@pytest.mark.parametrize("p, s, want", [(-0.004, -0.0004, "+0.00 ppm, ion_score 0.000"),
                                        (-0.0049, 0.0, "+0.00 ppm, ion_score 0.000"),
                                        (0.004, -0.0, "+0.00 ppm, ion_score 0.000"),
                                        (-0.006, -0.0006, "-0.01 ppm, ion_score -0.001")])
def test_no_negative_zero(p, s, want):
    """A value that rounds to zero prints unsigned zero: never '-0.00 ppm' or 'ion_score -0.000'."""
    t = DC.scored_text(dict(name="X", kind="alt", ppm=p, score=s))
    assert t == f"X (alt, {want})"
    assert "-0.00 " not in t and "-0.000" not in t.replace("-0.001", "")


def test_no_negative_zero_in_the_record():
    S = _with_scores(_prepared([ROW], comps=COMPS[:1]), {"C9H12O5 [M+NO3]-": ("alt", -0.001, -0.0001)})
    assert _level(S).iloc[0].competitors_scored == "C9H12O5 [M+NO3]- (alt, +0.00 ppm, ion_score 0.000)"


MANY = ["C9H12O5", "C8H8N2O5", "C12H20O3", "C7H8O6", "C11H14O4", "C6H6N2O6", "C13H22O2", "C8H12O6"]


def test_more_than_six_competitors_are_all_written():
    """Every competitor left is written (no cut at 6), in the competitors_left order, each with its own numbers."""
    comps = [(*ROWKEY, f, "[M+NO3]-", "left") for f in MANY]
    scored = {f"{f} [M+NO3]-": ("alt", 0.01 * (k + 1), 0.5 + 0.01 * k) for k, f in enumerate(MANY)}
    r = _level(_with_scores(_prepared([ROW], comps=comps), scored)).iloc[0]
    parts = r.competitors_scored.split("; ")
    assert len(parts) == len(MANY) == 8 and r.evidence.startswith("5a · competitors left (8)")
    names = r.competitors_left.split("; ")
    assert [p.split(" (")[0] for p in parts] == names and sorted(names) == sorted(f"{f} [M+NO3]-" for f in MANY)
    for p in parts:
        k = MANY.index(p.split(" ")[0])
        assert p.endswith(f"(alt, +{0.01 * (k + 1):.2f} ppm, ion_score {0.5 + 0.01 * k:.3f})"), p


@pytest.mark.parametrize("order", ["falling", "rising"])
def test_pass_a_writes_the_max_score_not_the_last_seen(order):
    """The ion_score written is the best over the files, whichever order the alternatives come in (falling or rising
    score), with the file it comes from; the ppm is that best alternative's (it is inside its file's window), in
    either order."""
    from tests.test_levels_orbi_carry import ABOVE, MU, MU2, TWO, _ctx, _pair
    ctx = _ctx(mus=TWO)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU2, ion_score=0.93), False, "f2"),
            (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.61), False, "f1"),
            (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.70), False, "f1")]
    if order == "rising":
        alts = alts[::-1]
    pr = _pair(ctx, ABOVE[0], alts)
    pairs = {pr["key"]: pr}
    q1 = CP._q1_serial(ctx, pairs, 1)
    c = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}["C11H20O3 [M-H]-"]
    assert c["score"] == pytest.approx(0.93) and c["score_file"] == "f2"
    assert c["ppm"] == pytest.approx(MU2) and c["ppm_file"] == "f2"
    facts = pd.DataFrame([dict(neutral_formula=ABOVE[0], adduct="[M-H]-", ion_only=False, lead=False)])
    _rows, comps = CP.pass_b(ctx, facts, pairs, q1)
    row = comps.set_index("competitor").loc["C11H20O3 [M-H]-"]
    assert row["ion_score"] == pytest.approx(0.93) and row["ion_score_file"] == "f2" and row["ppm_file"] == "f2"
    txt = DC.scored_text(dict(name="C11H20O3 [M-H]-", kind=row["kind"], ppm=row["ppm"], score=row["ion_score"],
                              file=row["ion_score_file"], pfile=row["ppm_file"]))
    assert txt.endswith("ion_score 0.930, file f2)")


@pytest.mark.parametrize("order", ["f1 first", "f2 first"])
def test_equal_scores_in_two_files_name_the_file_by_a_stable_key(order):
    """Two files give one competitor the same best ion_score: the file written is the one whose id sorts first,
    whatever order the files come in."""
    from tests.test_levels_orbi_carry import ABOVE, MU, TWO, _ctx, _pair
    ctx = _ctx(mus=TWO)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.9), False, "f1"),
            (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.9), False, "f2")]
    if order == "f2 first":
        alts = alts[::-1]
    pr = _pair(ctx, ABOVE[0], alts)
    q1 = CP._q1_serial(ctx, {pr["key"]: pr}, 1)
    c = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}["C11H20O3 [M-H]-"]
    assert c["score"] == pytest.approx(0.9) and c["score_file"] == "f1"


@pytest.mark.parametrize("ppm2", [0.0, 0.05])
def test_equal_scores_in_two_files_write_one_ppm_whatever_the_files_order(ppm2):
    """Two files give one competitor the same best ion_score, both alternatives inside the window: the ppm written is
    the score file's own alternative's (the file whose id sorts first), so the competitor record is the same in
    either file order, with an equal or a different ppm in the second file."""
    from tests.test_levels_orbi_carry import ABOVE, MU, TWO, _ctx, _pair
    got = []
    for order in ("f1 first", "f2 first"):
        ctx = _ctx(mus=TWO)
        alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.9), False, "f1"),
                (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU + ppm2, ion_score=0.9), False, "f2")]
        if order == "f2 first":
            alts = alts[::-1]
        pr = _pair(ctx, ABOVE[0], alts)
        q1 = CP._q1_serial(ctx, {pr["key"]: pr}, 1)
        c = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}["C11H20O3 [M-H]-"]
        assert c["score_file"] == "f1" and c["ppm_file"] == "f1" and c["ppm"] == pytest.approx(MU)
        got.append(DC.scored_text(dict(name=c["name"], kind=c["kind"], ppm=c["ppm"], score=c["score"],
                                       file=c["score_file"], pfile=c["ppm_file"])))
    assert got[0] == got[1] and got[0].endswith("ion_score 0.900, file f1)")


def test_a_higher_score_in_another_file_writes_that_file_s_ppm():
    """Without a tie the written ppm is the best-scoring alternative's when it is inside the window, not the first
    alternative in the files' order."""
    from tests.test_levels_orbi_carry import ABOVE, MU, TWO, _ctx, _pair
    ctx = _ctx(mus=TWO)
    alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU + 0.05, ion_score=0.8), False, "f2"),
            (dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.9), False, "f1")]
    pr = _pair(ctx, ABOVE[0], alts)
    q1 = CP._q1_serial(ctx, {pr["key"]: pr}, 1)
    c = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}["C11H20O3 [M-H]-"]
    assert c["score_file"] == "f1" and c["ppm_file"] == "f1" and c["ppm"] == pytest.approx(MU)


# --------------------------------------------------------------------------- the ppm whatever the files' order
from tests.test_levels_orbi_carry import MU, MU2  # noqa: E402 -- the files' window centres

MU3 = -0.30                                      # a third file's window centre
OUT = 5.0                                        # an alternative outside every window
PERM_CASES = {
    # the best score in one file, inside its window: that alternative's ppm
    "best in window": ([("f1", MU, 0.7), ("f2", MU2, 0.95), ("f3", MU3, 0.8)], "f2"),
    # equal best scores, the score file's (the id that sorts first) alternative outside the window, two others in:
    # the in-window alternative of the file whose id sorts first
    "tie, score file out": ([("f1", OUT, 0.9), ("f2", MU2, 0.9), ("f3", MU3, 0.5)], "f2"),
    # no tie, the best score outside the window: the in-window alternative of the file whose id sorts first
    "best out, no tie": ([("f3", OUT, 0.95), ("f2", MU2, 0.8), ("f1", MU, 0.7)], "f1"),
    # no score anywhere: the in-window alternative of the file whose id sorts first
    "no scores": ([("f2", MU2, None), ("f3", MU3, None), ("f1", OUT, None)], "f2"),
}


@pytest.mark.parametrize("case", sorted(PERM_CASES))
def test_the_written_ppm_and_its_file_are_the_same_in_every_file_order(case):
    """Three files, every order of their alternatives: the competitor's ppm, ppm_file, ion_score and ion_score_file
    are one value each, and the ppm is that file's own alternative's."""
    import itertools

    from tests.test_levels_orbi_carry import ABOVE, _ctx, _pair
    spec, want = PERM_CASES[case]
    mus = (("f1", MU), ("f2", MU2), ("f3", MU3))
    got = set()
    for perm in itertools.permutations(spec):
        ctx = _ctx(mus=mus)
        alts = [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=p, **({} if s is None else dict(ion_score=s))),
                 False, f) for f, p, s in perm]
        pr = _pair(ctx, ABOVE[0], alts)
        q1 = CP._q1_serial(ctx, {pr["key"]: pr}, 1)
        c = {c["name"]: c for c in q1[pr["key"]]["cands"][1:]}["C11H20O3 [M-H]-"]
        got.add((c["ppm"], c["ppm_file"], c["score"], c["score_file"], c["kind"]))
    assert len(got) == 1, got
    ppm, pfile, _s, _sf, _k = got.pop()
    assert pfile == want and ppm == pytest.approx(dict((f, p) for f, p, _ in spec)[want])


# --------------------------------------------------------------------------- the uncounted readings, every file order
UNC_ALTS = {  # file: [(formula, ppm, ion_score)], every alternative tied
    "a": [("C10H9F5O", 3.0, 0.5), ("C20H23F", 3.5, 0.9)],
    "b": [("C10H9F5O", 4.0, 0.9), ("C20H23F", 2.5, 0.5)],
    "c": [("C10H9F5O", 2.0, 0.9), ("C20H23F", 3.5, 0.5)],
}


def _unc_run(order):
    """The families test set-up (a urea run whose fluorinated family opens in the shadow space only) on three files
    in ``order``; the CHO urea row's engine alternatives (UNC_ALTS) are F readings only the shadow admits."""
    import json

    import tests.test_levels_families as TF
    rows = [("p1",) + TF.CHO_UREA + ("Assigned", "cheminfo+grid"), TF.JUNK_F]
    pf = {}
    for sid in order:
        led = TF._ledger(rows)
        led.loc[led["peak_id"] == "p1", "alternatives"] = json.dumps(
            [dict(formula=f, adduct="[M+H]+", ppm=p, ion_score=s) for f, p, s in UNC_ALTS[sid]])
        led.loc[led["peak_id"] == "p1", "tied"] = True
        pf[sid] = led
    s = TF._summary([dict(sample_id=k, height_gate_cps=100.0, degeneracy_cal={"mu": 0.0, "sigma": 0.3})
                     for k in order])
    ctx = TF.CX.build_run_context(s, pf, TF.CX.run_windows(s, pf), name="t")
    key = TF.CHO_UREA
    facts = pd.DataFrame([dict(neutral_formula=key[0], adduct=key[1], mz=TF.C.ion_mz(*key), ion="", ppm=0.0,
                               ion_only=False, lead=False)])
    pairs = TF.CX.pairs_from_files(pf, facts)
    return ctx, facts, pairs, key


def test_the_uncounted_readings_are_the_same_in_every_file_order():
    """An uncounted (shadow-only) engine reading writes its ppm and ppm_file by the counted competitors' rule (the
    best-scoring alternative's, equal scores: the file whose id sorts first), its row's kind is its source (an
    engine tie, not 'mass'), and the uncounted tail of competitors_left has one order, whatever the files' order."""
    import itertools
    got_q1, got_rows = set(), set()
    for order in itertools.permutations("abc"):
        ctx, facts, pairs, key = _unc_run(order)
        q1 = CP.q1_pass(ctx, pairs, 1)
        unc = q1[key]["cands"][0]["uncounted"]
        got_q1.add(tuple((u["name"], u["ppm"], u["ppm_file"], u["src"]) for u in unc))
        _rows, comps = CP.pass_b(ctx, facts, pairs, q1)
        cu = comps[comps["status"] == CP.UNCOUNTED]
        got_rows.add(tuple(cu[["competitor", "kind", "ppm", "ppm_file"]].itertuples(index=False, name=None)))
    assert len(got_q1) == 1 and len(got_rows) == 1, (got_q1, got_rows)
    unc = {u[0]: u[1:] for u in got_q1.pop()}
    assert unc["C10H9F5O [M+H]+"] == (4.0, "b", "tie+tie+tie")     # 0.9 in b and c: b sorts first
    assert unc["C20H23F [M+H]+"] == (3.5, "a", "tie+tie+tie")      # the best score, in a
    names = list(unc)
    assert names.index("C20H23F [M+H]+") < names.index("C10H9F5O [M+H]+")   # ordered by that ppm
    rows = {r[0]: r[1:] for r in got_rows.pop()}
    assert rows["C10H9F5O [M+H]+"] == ("tie+tie+tie", 4.0, "b")
    assert {n: k for n, (k, _p, _f) in rows.items()} == {n: u[2] for n, u in unc.items()}   # kind: its source
    assert all(f == "" for n, (_k, _p, f) in rows.items() if unc[n][2].startswith("mass"))  # a mass reading: no file


def test_a_promoted_uncounted_reading_carries_its_ppm_file(monkeypatch):
    """A committed reading whose own heteroatom no line confirms counts its uncounted readings as competitors: the
    promoted engine reading carries the same ppm and ppm_file in every file order."""
    from peaky.assignment.levels import lines as LN
    real = LN.q1_isotopes

    def no_own_line(ctx_, pair, cands, nmin):
        out = real(ctx_, pair, cands, nmin)
        cands[0]["matched_els"] = set()
        return out
    monkeypatch.setattr(LN, "q1_isotopes", no_own_line)
    monkeypatch.setattr(CP, "unconfirmed_heteroatoms", lambda *a, **k: frozenset({"X"}))
    got = set()
    for order in (("a", "b", "c"), ("c", "b", "a"), ("b", "a", "c")):
        ctx, _facts, pairs, key = _unc_run(order)
        q = CP.q1_pass(ctx, pairs, 1)[key]
        assert q["cands"][0]["uncounted"] == []
        got.add(tuple((c["name"], c["kind"], c["ppm"], c["ppm_file"]) for c in q["cands"][1:]))
    assert len(got) == 1, got
    c = {x[0]: x[1:] for x in got.pop()}
    assert c["C10H9F5O [M+H]+"] == ("tie+tie+tie", 4.0, "b") and c["C20H23F [M+H]+"] == ("tie+tie+tie", 3.5, "a")


# --------------------------------------------------------------------------- one competitor text in every file order
def _perm_pass_b(alts_by_file, order):
    """Pass A + B over three files whose engine alternatives (``alts_by_file``: {file: [(alt, tied)]}) are met in
    ``order``: (the competitor rows left, as (name, kind, ppm, ppm_file) tuples; competitors_left of the pass-B row)."""
    from tests.test_levels_orbi_carry import ABOVE, _ctx, _pair
    ctx = _ctx(mus=(("f1", MU), ("f2", MU2), ("f3", MU3)))
    alts = [(dict(a), t, f) for f in order for a, t in alts_by_file.get(f, [])]
    pr = _pair(ctx, ABOVE[0], alts)
    pairs = {pr["key"]: pr}
    q1 = CP._q1_serial(ctx, pairs, 1)
    facts = pd.DataFrame([dict(neutral_formula=ABOVE[0], adduct="[M-H]-", ion_only=False, lead=False)])
    rows, comps = CP.pass_b(ctx, facts, pairs, q1)
    left = comps[comps["status"] != "excluded"]
    return (tuple((r.competitor, r.kind, None if pd.isna(r.ppm) else round(float(r.ppm), 9), r.ppm_file)
                  for r in left.itertuples()), rows.iloc[0]["competitors_left"])


def _every_order(alts_by_file):
    import itertools
    return {_perm_pass_b(alts_by_file, order) for order in itertools.permutations(("f1", "f2", "f3"))}


def _ion_key(n, a):
    from tests.test_levels_orbi_carry import _ctx
    return str(_ctx().space.canon(n, a))


# two counted competitors whose sort keys are equal, in two files; their formula order is the reverse of their
# ion-key order, so the tie-break shows which key decides
TIE_A, TIE_B = "C10H10O5", "C10H11NO4"


def test_counted_competitors_with_equal_sort_keys_take_the_ion_key_order():
    """Two tied engine alternatives without a ppm (both sort at NO_KEY_ORDER) and two at the window centre +0.1 and
    -0.1 ppm: one competitor order in every order of the three files, the ion-key order."""
    from tests.test_levels_orbi_carry import _ctx
    assert sorted([TIE_A, TIE_B]) != [n for _k, n in sorted((_ion_key(n, "[M-H]-"), n) for n in (TIE_A, TIE_B))]
    want = [f"{n} [M-H]-" for _k, n in sorted((_ion_key(n, "[M-H]-"), n) for n in (TIE_A, TIE_B))]
    no_ppm = {"f1": [(dict(formula=TIE_A, adduct="[M-H]-", ion_score=0.8), True)],
              "f2": [(dict(formula=TIE_B, adduct="[M-H]-", ion_score=0.9), True)]}
    mu = _ctx(mus=(("f1", MU), ("f2", MU2), ("f3", MU3))).run_window[0]
    sym = {"f1": [(dict(formula=TIE_A, adduct="[M-H]-", ppm=mu + 0.1, ion_score=0.8), False)],
           "f2": [(dict(formula=TIE_B, adduct="[M-H]-", ppm=mu - 0.1, ion_score=0.9), False)]}
    for case in (no_ppm, sym):
        got = _every_order(case)
        assert len(got) == 1, got
        rows, left = got.pop()
        assert [r[0] for r in rows] == want and left == "; ".join(want)


def test_an_ion_met_as_two_alias_readings_has_one_name_in_every_file_order():
    """One ion read as C10H17NO6 [M-H]- in one file and as C10H16O3 [M+NO3]- in another (the same ion composition):
    one competitor with ONE name in every order of the files -- the reading that sorts first (formula, adduct)."""
    from peaky.assignment.levels import space as SP
    assert SP.ion_counts_of("C10H17NO6", "[M-H]-") == SP.ion_counts_of("C10H16O3", "[M+NO3]-")
    case = {"f1": [(dict(formula="C10H17NO6", adduct="[M-H]-", ppm=MU, ion_score=0.8), False)],
            "f2": [(dict(formula="C10H16O3", adduct="[M+NO3]-", ppm=MU2, ion_score=0.9), False)]}
    got = _every_order(case)
    assert len(got) == 1, got
    rows, left = got.pop()
    assert [r[0] for r in rows] == ["C10H16O3 [M+NO3]-"] and left == "C10H16O3 [M+NO3]-"
    assert CP.alt_order((case["f2"][0][0], False, "f2")) < CP.alt_order((case["f1"][0][0], False, "f1"))


def test_ms2_reads_the_alias_competitor_alike_in_every_file_order():
    """levels.ms2 matches a beaten rival by its ion: the one competitor name the record writes for an alias ion
    gives one MS2 key in every file order, the key of either alias reading."""
    import itertools
    case = {"f1": [(dict(formula="C10H17NO6", adduct="[M-H]-", ppm=MU, ion_score=0.8), False)],
            "f2": [(dict(formula="C10H16O3", adduct="[M+NO3]-", ppm=MU2, ion_score=0.9), False)]}
    keys = set()
    for order in itertools.permutations(("f1", "f2", "f3")):
        _rows, left = _perm_pass_b(case, order)
        keys.add(tuple(k for _nm, k in MS2._competitor_keys(left)))
    assert len(keys) == 1
    (k,), = keys
    assert k == MS2._pair_key("C10H17NO6", "[M-H]-") == MS2._pair_key("C10H16O3", "[M+NO3]-")


def test_a_competitor_tied_in_one_file_and_in_window_in_another_has_one_kind():
    """The kind ('tie' / 'alt' / '+tie') is read over the alternatives in one fixed order (competitors.alt_order),
    so a competitor tied in one file and only in window in another writes one kind whatever the files' order."""
    case = {"f1": [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU, ion_score=0.8), True)],
            "f2": [(dict(formula="C11H20O3", adduct="[M-H]-", ppm=MU2, ion_score=0.9), False)]}
    got = _every_order(case)
    assert len(got) == 1, got
    rows, _left = got.pop()
    assert [r[1] for r in rows] == ["tie"]


UNC_TIE = ("C10H8F6", "C10H9F5O")         # formula order is the reverse of their ion-key order on [M+H]+


def test_uncounted_readings_with_equal_sort_keys_take_the_ion_key_order():
    """Two uncounted (shadow-only) engine readings without a ppm (both sort at NO_KEY_ORDER), met in each file in
    the opposite order: one `not counted` order in every file order, the ion-key order (not the formula order)."""
    import itertools
    import json

    import tests.test_levels_families as TF
    from peaky.assignment import degeneracy as DG
    keys = {f: str(DG._canonical_ion(f, "[M+H]+")) for f in UNC_TIE}      # the ion key the space writes
    by_key = [f for _k, f in sorted((k, f) for f, k in keys.items())]
    assert by_key != sorted(UNC_TIE)
    got = set()
    for order in itertools.permutations("abc"):
        rows = [("p1",) + TF.CHO_UREA + ("Assigned", "cheminfo+grid"), TF.JUNK_F]
        pf = {}
        for i, sid in enumerate(order):
            led = TF._ledger(rows)
            alts = [dict(formula=f, adduct="[M+H]+", ion_score=0.5) for f in (UNC_TIE if i % 2 else UNC_TIE[::-1])]
            led.loc[led["peak_id"] == "p1", "alternatives"] = json.dumps(alts)
            led.loc[led["peak_id"] == "p1", "tied"] = True
            pf[sid] = led
        s = TF._summary([dict(sample_id=k, height_gate_cps=100.0, degeneracy_cal={"mu": 0.0, "sigma": 0.3})
                         for k in order])
        ctx = TF.CX.build_run_context(s, pf, TF.CX.run_windows(s, pf), name="t")
        key = TF.CHO_UREA
        facts = pd.DataFrame([dict(neutral_formula=key[0], adduct=key[1], mz=TF.C.ion_mz(*key), ion="", ppm=0.0,
                                   ion_only=False, lead=False)])
        pairs = TF.CX.pairs_from_files(pf, facts)
        unc = CP.q1_pass(ctx, pairs, 1)[key]["cands"][0]["uncounted"]
        got.add(tuple(u["name"] for u in unc if u["neutral"] in UNC_TIE))
    assert len(got) == 1, got
    assert list(got.pop()) == [f"{f} [M+H]+" for f in by_key]
