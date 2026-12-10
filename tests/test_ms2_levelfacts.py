"""The MS2 facts the evidence scale reads (peaky.ms2.levelfacts; docs/EVIDENCE_LEVELS.md §7.4).

A loss: a neutral loss gives 3b only for a (loss, ion form) pair that beats its own mass decoys in the run -- and only for a
pair a 2026 chamber campaign's MS2 decoy work tested and passed (-CO2 from [M-H]-, -H2O2 on [M+NH4]+); an adduct loss
never counts; the row names the loss. Ion and split: MS2 may establish the ion (an arbitration verdict over its rivals) and the split (the reagent's
release). No MS2 3a. Synthetic, offline."""
import numpy as np
import pandas as pd
import pytest

from peaky.chem import chemistry as C
from peaky.ms2 import arbitrate as AR
from peaky.ms2 import channels as CH
from peaky.ms2 import levelfacts as LF
from peaky.ms2 import subformula as SF

ACID = "C10H15O4-"          # [M-H]- of C10H16O4
OTHER = "C9H11O5-"          # [M-H]- of C9H12O5 (its rival in arbitration)
NH4ION = "C10H20NO4+"       # [M+NH4]+ of C10H16O4
CO2 = C.neutral_mass("CO2")
H2O2 = C.neutral_mass("H2O2")


def _mz(ion):
    counts, q = SF.parse_ion(ion)
    return C.neutral_mass(counts) - q * C.M_E


def _readings(ion, n_spectra, n_hits, loss_mass, *, decoy_hits=0, shift_mda=7.0):
    """Readings of `n_spectra` spectra of `ion` (its precursor read at rank 1); `n_hits` of them hold a peak at
    precursor - loss, `decoy_hits` a peak at precursor - (loss + shift)."""
    mp = _mz(ion)
    rows = []
    for s in range(n_spectra):
        sp = f"{mp:.4f}@hcd{s}"
        rows.append(dict(spectrum=sp, parent=ion, mz_cal=mp, is_precursor=True, rank=1))
        if s < n_hits:
            rows.append(dict(spectrum=sp, parent=ion, mz_cal=mp - loss_mass, is_precursor=False, rank=1))
        if s < decoy_hits:
            rows.append(dict(spectrum=sp, parent=ion, mz_cal=mp - loss_mass - shift_mda * 1e-3, is_precursor=False,
                             rank=1))
        rows.append(dict(spectrum=sp, parent=ion, mz_cal=60.0 + 0.37 * s, is_precursor=False, rank=1))  # filler
    return pd.DataFrame(rows)


def _adducts(**forms):
    return {ion: CH.ion_adduct(ion, lab) for ion, lab in forms.items()}


# --------------------------------------------------------------------------- the decoy test (a class loss)
def test_the_qualifying_pairs_are_the_two_the_decoy_work_passed():
    assert LF.LOSS_PAIRS == {("CO2", "[M-H]-"), ("H2O2", "[M+NH4]+")}
    assert tuple(LF.DECOY_SHIFTS_MDA) == tuple(AR.DECOY_SHIFTS_MDA)


def test_a_mass_specific_loss_beats_its_decoys():
    r = _readings(ACID, 40, 20, CO2)
    d = LF.loss_decoys(r, _adducts(**{ACID: "[M-H]-"}), tol_ppm=5.0, tol_mda=0.3)
    row = d[(d["loss"] == "CO2") & (d["adduct"] == "[M-H]-")].iloc[0]
    assert row["n"] == 40 and row["hits"] == 20 and row["real"] == pytest.approx(0.5)
    assert row["decoy"] == 0.0 and row["passes"]
    assert list(d.columns) == list(LF.LOSS_DECOY_COLUMNS)


def test_a_loss_at_its_decoys_rate_fails():
    """-H2O2 on low-O nitrate was at chance (1.0x): a product as often at a decoy position as at the loss fails."""
    r = _readings(ACID, 40, 20, CO2, decoy_hits=20)       # each decoy shift tested: 1 of 8 hits -> ratio 8
    row = LF.loss_decoys(r, _adducts(**{ACID: "[M-H]-"}), tol_ppm=5.0, tol_mda=0.3).iloc[0]
    assert row["ratio"] < LF.LOSS_DECOY_RATIO_MIN and not row["passes"]
    assert "ratio" in row["why"]


def test_too_few_hits_fail_however_clean():
    r = _readings(ACID, 40, LF.LOSS_DECOY_HITS_MIN - 1, CO2)
    row = LF.loss_decoys(r, _adducts(**{ACID: "[M-H]-"}), tol_ppm=5.0, tol_mda=0.3).iloc[0]
    assert not row["passes"] and "hits" in row["why"]


def test_only_ions_of_the_pair_form_enter_its_test():
    """The test is per loss AND channel: [M+NH4]+ spectra never count for -CO2 from [M-H]-."""
    r = _readings(NH4ION, 40, 20, CO2)
    d = LF.loss_decoys(r, _adducts(**{NH4ION: "[M+NH4]+"}), tol_ppm=5.0, tol_mda=0.3)
    assert d[(d["loss"] == "CO2")]["n"].sum() == 0
    assert not d[d["loss"] == "CO2"]["passes"].any()


def test_no_adducts_no_test():
    assert LF.loss_decoys(_readings(ACID, 40, 20, CO2), None, tol_ppm=5.0, tol_mda=0.3).empty


# --------------------------------------------------------------------------- the facts per target ion
def _classes(rows):
    base = {c: np.nan for c in CH.CLASS_COLUMNS}
    return pd.DataFrame([{**base, **r} for r in rows])


def _fragments(rows):
    base = dict(parent_mz=np.nan, fragment="", candidates="", n_candidates=1, losses="", call="", basis="composition",
                n_spectra=3)
    return pd.DataFrame([{**base, **r} for r in rows])


def _acid_run(*, call=ACID, n_hits=20, loss="CO2", decoy_hits=0):
    pm = round(_mz(ACID), 4)
    r = _readings(ACID, 40, n_hits, CO2, decoy_hits=decoy_hits)
    ad = _adducts(**{ACID: "[M-H]-"})
    cl = _classes([dict(parent_mz=pm, ion=ACID, role="target", ion_mz=_mz(ACID), adduct="[M-H]-", frag=0.4)])
    fr = _fragments([dict(parent_mz=pm, fragment="C9H15O2-", candidates=ACID, losses=f"{ACID}: {loss}", call=call)])
    return r, fr, cl, ad


def test_a_qualifying_loss_names_the_loss_and_its_test():
    r, fr, cl, ad = _acid_run()
    dec = LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)
    f = LF.level_facts(fr, cl, None, ad, dec).iloc[0]
    assert f["ion"] == ACID and f["adduct"] == "[M-H]-" and f["role"] == "target"
    assert f["loss"] == "CO2" and f["loss_text"] == "-CO2 from [M-H]-"
    assert f["loss_products"] == "C9H15O2-"
    assert "decoys" in f["loss_how"] and "x" in f["loss_how"]
    assert list(LF.level_facts(fr, cl, None, ad, dec).columns) == list(LF.LEVEL_FACT_COLUMNS)


def test_loss_mutant_the_run_test_fails_no_loss():
    r, fr, cl, ad = _acid_run(decoy_hits=20)
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == "" and "decoy test failed" in f["loss_how"]


def test_loss_mutant_a_shared_fragment_gives_nothing():
    """The product must be attributed to the target ion alone (attribute: call == the ion)."""
    r, fr, cl, ad = _acid_run(call="ambiguous")
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == ""


def test_loss_mutant_another_loss_gives_nothing():
    r, fr, cl, ad = _acid_run(loss="H2O")
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == ""


def test_h2o2_on_a_nitrate_cluster_never_counts():
    """A class loss: not -H2O2 on (low-O) nitrate: the pair has no passing decoy test, so it gives nothing however clean."""
    ion = "C10H16^NO9-"         # [M+^NO3]- of C10H16O6
    pm = round(_mz(ion), 4)
    r = _readings(ion, 40, 20, H2O2)
    ad = _adducts(**{ion: "[M+^NO3]-"})
    cl = _classes([dict(parent_mz=pm, ion=ion, role="target", ion_mz=_mz(ion), adduct="[M+^NO3]-", frag=0.4)])
    fr = _fragments([dict(parent_mz=pm, fragment="C10H14^NO7-", candidates=ion, losses=f"{ion}: H2O2", call=ion)])
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == ""


def test_a_loss_counts_only_on_its_own_ion_form_even_with_a_passing_decoy_row():
    """_loss_fact's form filter (LOSS_PAIRS is per loss AND ion form): -CO2 qualifies from [M-H]- only. A -CO2 read
    off a nitrate cluster stays no fact even where a decoy row for that form would pass -- the filter alone holds."""
    ion = "C10H16NO7-"                                 # [M+NO3]- of C10H16O4
    pm = round(_mz(ion), 4)
    fr = _fragments([dict(parent_mz=pm, fragment="C9H16NO5-", candidates=ion, losses=f"{ion}: CO2", call=ion)])
    ad = CH.ion_adduct(ion, "[M+NO3]-")
    dec = pd.DataFrame([dict(loss="CO2", adduct="[M+NO3]-", n=40, real=0.5, decoy=0.0, ratio=99.0, passes=True,
                             why="")])
    f = LF._loss_fact(ion, "[M+NO3]-", ad, pm, fr, dec)
    assert f["loss"] == "" and f["loss_how"] == ""
    # the same frames on the pair's own form give the fact (the test can fail)
    acid = "C10H15O4-"
    pa = round(_mz(acid), 4)
    fr2 = _fragments([dict(parent_mz=pa, fragment="C9H15O2-", candidates=acid, losses=f"{acid}: CO2", call=acid)])
    f2 = LF._loss_fact(acid, "[M-H]-", CH.ion_adduct(acid, "[M-H]-"), pa, fr2, dec.assign(adduct="[M-H]-"))
    assert f2["loss"] == "CO2" and f2["loss_text"] == "-CO2 from [M-H]-"


def test_an_adduct_loss_never_counts(monkeypatch):
    """Even a pair added to the list: -NH3 off [M+NH4]+ is the reagent's release, never a class loss."""
    monkeypatch.setattr(LF, "LOSS_PAIRS", LF.LOSS_PAIRS | {("H3N", "[M+NH4]+")})
    pm = round(_mz(NH4ION), 4)
    r = _readings(NH4ION, 40, 20, C.neutral_mass("H3N"))
    ad = _adducts(**{NH4ION: "[M+NH4]+"})
    cl = _classes([dict(parent_mz=pm, ion=NH4ION, role="target", ion_mz=_mz(NH4ION), adduct="[M+NH4]+", frag=0.4)])
    fr = _fragments([dict(parent_mz=pm, fragment="C10H17O4+", candidates=NH4ION, losses=f"{NH4ION}: H3N",
                          call=NH4ION)])
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == "" and "adduct loss" in f["loss_how"]


def test_h2o2_on_an_ammonium_adduct_counts():
    pm = round(_mz(NH4ION), 4)
    r = _readings(NH4ION, 40, 20, H2O2)
    ad = _adducts(**{NH4ION: "[M+NH4]+"})
    cl = _classes([dict(parent_mz=pm, ion=NH4ION, role="target", ion_mz=_mz(NH4ION), adduct="[M+NH4]+", frag=0.4)])
    fr = _fragments([dict(parent_mz=pm, fragment="C10H18NO2+", candidates=NH4ION, losses=f"{NH4ION}: H2O2",
                          call=NH4ION)])
    f = LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).iloc[0]
    assert f["loss"] == "H2O2" and f["loss_text"] == "-H2O2 from [M+NH4]+"


def test_a_co_isolate_gets_no_fact():
    r, fr, cl, ad = _acid_run()
    cl["role"] = "co-isolate"
    assert LF.level_facts(fr, cl, None, ad, LF.loss_decoys(r, ad, tol_ppm=5.0, tol_mda=0.3)).empty


# --------------------------------------------------------------------------- the reagent's release (the split)
def test_reagent_release_pins_the_split():
    pm = round(_mz(NH4ION), 4)
    ad = _adducts(**{NH4ION: "[M+NH4]+"})
    cl = _classes([dict(parent_mz=pm, ion=NH4ION, role="target", ion_mz=_mz(NH4ION), adduct="[M+NH4]+", frag=0.6,
                        share_reagent_ion=0.0, share_reagent_loss=0.55, share_reagent_loss_small=0.2,
                        **{"class": CH.CLASS_ADDUCT})])
    f = LF.level_facts(_fragments([]), cl, None, ad, None).iloc[0]
    assert f["release"] and f["release_share"] == pytest.approx(0.75)
    assert f["release_how"].startswith("reagent release 75 % of its own products")
    assert "class adduct" in f["release_how"]


@pytest.mark.parametrize("change", [dict(share_reagent_loss=0.3), dict(frag=0.05), {"class": CH.CLASS_COVALENT},
                                    {"class": CH.CLASS_UNKNOWN}])
def test_release_mutants_too_little_release_too_little_fragmentation_or_no_adduct_class(change):
    """A covalent ion that releases its reagent only past COVALENT_ECM (a protonated amide losing NH3, the ammonium
    adduct's formula twin) is no reagent release: the class must read 'adduct'."""
    pm = round(_mz(NH4ION), 4)
    ad = _adducts(**{NH4ION: "[M+NH4]+"})
    row = dict(parent_mz=pm, ion=NH4ION, role="target", ion_mz=_mz(NH4ION), adduct="[M+NH4]+", frag=0.6,
               share_reagent_ion=0.0, share_reagent_loss=0.75, share_reagent_loss_small=0.0,
               **{"class": CH.CLASS_ADDUCT})
    f = LF.level_facts(_fragments([]), _classes([{**row, **change}]), None, ad, None).iloc[0]
    assert not f["release"]


def test_a_form_with_no_group_releases_nothing():
    r, fr, cl, ad = _acid_run()
    cl["share_reagent_loss"] = 0.9
    cl["class"] = CH.CLASS_ADDUCT
    f = LF.level_facts(fr, cl, None, ad, None).iloc[0]
    assert not f["release"]


# --------------------------------------------------------------------------- the ion (arbitration)
def _arb(verdicts, winner):
    pm = round(_mz(ACID), 4)
    return pd.DataFrame([dict(parent_mz=pm, group="g", rival=rv, verdict=vd, winner=winner, explained=0.6,
                              chance=0.05) for rv, vd in verdicts.items()])


def test_a_supported_rival_is_the_ion_established_by_ms2():
    r, fr, cl, ad = _acid_run()
    a = _arb({ACID: AR.SUPPORTED, OTHER: AR.OUTSCORED}, ACID)
    f = LF.level_facts(fr, cl, a, ad, None).iloc[0]
    assert f["ion_established"] and f["beaten_rivals"] == OTHER
    assert f["ion_how"].startswith("MS2 arbitration: supported over C9H11O5- (outscored)")


@pytest.mark.parametrize("verdicts,winner", [({ACID: AR.UNDECIDED, OTHER: AR.UNDECIDED}, ""),
                                             ({ACID: AR.OUTSCORED, OTHER: AR.SUPPORTED}, OTHER)])
def test_ion_mutants_undecided_or_outscored_establish_nothing(verdicts, winner):
    r, fr, cl, ad = _acid_run()
    f = LF.level_facts(fr, cl, _arb(verdicts, winner), ad, None).iloc[0]
    assert not f["ion_established"] and f["beaten_rivals"] == ""


def test_no_ms2_code_names_a_structure_or_3a():
    """No 3a, and the narrow reading of the ion and split: no MS2 fact here is a library match, a diagnostic set or a class name."""
    assert not {"structure", "library", "class_name", "level"} & set(LF.LEVEL_FACT_COLUMNS)


# --------------------------------------------------------------------------- analyze writes the facts
def _acid_window(n_steps=6):
    """One synthetic [M-H]- window of C10H16O4: CO2 lost (C9H15O2-), at every energy."""
    from peaky.ms2 import analyze as AN
    from tests.test_ms2_breakdown import _synthetic
    pm = round(AN.ion_mz(ACID), 4)
    steps = [(e, {ACID: 1000.0 - 100 * k, "C9H15O2-": 50.0 + 100 * k})
             for k, e in enumerate(range(1, 1 + 5 * n_steps, 5))]
    return AN, _synthetic(pm, steps)


def test_analyze_run_writes_the_level_facts_and_the_decoy_test(tmp_path):
    AN, t = _acid_window()
    ions = AN.collect_ions([(ACID, float("nan"), AN.ion_mz(ACID))])
    res = AN.analyze_run(t, ions, adducts=_adducts(**{ACID: "[M-H]-"}), bootstrap=0)
    d = res.loss_decoys.set_index(["loss", "adduct"])
    assert d.loc[("CO2", "[M-H]-"), "hits"] == 6 and d.loc[("CO2", "[M-H]-"), "passes"]
    f = res.level_facts.iloc[0]
    assert (f["ion"], f["loss"], f["loss_text"]) == (ACID, "CO2", "-CO2 from [M-H]-")
    files = AN.write_outputs(res, t, str(tmp_path), figures=False)
    assert {"ms2_level_facts.csv", "ms2_loss_decoys.csv"} <= set(files)
    assert pd.read_csv(tmp_path / "ms2_level_facts.csv")["loss_text"].iloc[0] == "-CO2 from [M-H]-"


def test_analyze_run_without_adducts_writes_no_facts(tmp_path):
    AN, t = _acid_window()
    ions = AN.collect_ions([(ACID, float("nan"), AN.ion_mz(ACID))])
    res = AN.analyze_run(t, ions, bootstrap=0)
    assert res.level_facts is None and res.loss_decoys is None
    files = AN.write_outputs(res, t, str(tmp_path), figures=False)
    assert "ms2_level_facts.csv" not in files and not (tmp_path / "ms2_level_facts.csv").exists()
