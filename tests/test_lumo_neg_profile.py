"""The negative fluoranthene source (profiles.LUMO_NEG, context `lumo-neg`,
reagent library key `LUMO_neg`).

Pins: the profile and every alias; auto-detect reads [M]-. only as a WEAK
signature (a nitrate / bromide run with a stray [M]-. stamp still resolves to
its own reagent); [M]-. is mechanism-mapped in the standard notation but opens
only where a profile lists it in `adducts` (never detected into a run, never an
anchor, never a side channel, never a mechanism on an ion-only row); the
measured source-ion library (311 rows, 4 families, exact masses, unique metal
isotopologue labels, no protected analyte ion within reach, the 3 ppm cap and
the protected-ion guard); the library key for every built-in adduct list; the
labeller on a synthetic ledger; no isotope prediction for a metal-oxide row; the
batch library's bases; the context.
Repairs: no product-name alias; `peaky publish` / `publish-batch` resolve [M]-.
only for a run whose profile opened it (every other profile publishes what it
did before the channel was mapped); [M]-. is no minor channel on this profile
(arbitration penalty, commit gate, residual demote) and stays one elsewhere;
SO2-. / SO3-. commit through this context's known species; the source-table
loader fails with the line; the run-filter, carried-channel and batch ion-only
guards each have a test that fails without them.

Offline: no server. Run: pytest tests/test_lumo_neg_profile.py -q
"""
from __future__ import annotations

import csv
from collections import Counter

import pandas as pd
import pytest

from peaky import cli
from peaky.assignment import assign as A
from peaky.assignment import ledger as L
from peaky.assignment.passes import config as PCfg
from peaky.batch import nonanalyte as NA
from peaky.chem import chemistry as C
from peaky.chem import contexts as X
from peaky.chem import profiles as P
from peaky.chem import reagents as RG
from peaky.io import io_mascope as IO
from peaky.io import publish as PUB
from peaky.paths import pkg_data

KEY = "LUMO_neg"
EA = "[M]-."

#: the analyte ions this library must never label as source (the brief's list)
PROTECTED = (61.98837, 63.96245, 79.95736, 78.91889, 80.91684, 34.96940, 126.90502, 44.99820,
             59.01385, 89.02442, 112.98559, 145.96304, 126.96409, 144.96473, 184.98432,
             390.27756, 236.08430, 250.09995)


@pytest.fixture(autouse=True)
def _forget_offline_samples():
    yield
    for sid in list(IO._OFFLINE):
        if sid.startswith("eneg-"):
            IO.unregister_offline_sample(sid)


# --------------------------------------------------------------------------- the profile
def test_profile_is_registered_with_its_two_channels():
    p = P.PROFILES[KEY]
    assert p is P.LUMO_NEG and p.polarity == "-"
    assert p.adducts == ["[M-H]-", EA]
    assert p.normaliser == "tic" and p.reagent_ion_re is None
    assert p.detect_adduct == EA and p.detect_weak is True
    assert p.context == "lumo-neg"
    assert p.ion_only_channels == () and p.side_channels == ()


@pytest.mark.parametrize("alias", ["LUMO_neg", "lumo_neg", "lumo-", "lumo-neg", "easyic-", "easyic-neg",
                                   "EasyIC_neg", "easy-ic-", "fluoranthene-", "fluoranthene-anion",
                                   "electron-capture"])
def test_every_alias_resolves(alias):
    assert P.resolve(alias) is P.LUMO_NEG


def test_the_positive_profile_keeps_its_names():
    for a in ("easyic", "easyic+", "fluoranthene", "charge-transfer"):
        assert P.resolve(a) is P.EASYIC


def _mechs(*names):
    return pd.DataFrame({"ionization_mechanism": list(names)})


def test_auto_detect_is_not_hijacked_by_a_stray_electron_attachment_stamp():
    # a nitrate run with a stray [M]-. stamp: nitrate, alone (not NO3+LUMO_neg)
    assert P.resolve("auto", _mechs("[M+NO3]-", "[M-H]-", EA)) is P.NO3
    assert P.resolve("auto", _mechs("[M+^NO3]-", "[M-H]-", "-")) is P.NO3_15N   # legacy '-' spelling
    assert P.resolve("auto", _mechs("[M+Br]-", EA)) is P.BR
    assert P.resolve("auto", _mechs("[M+I]-", "[M-H]-", EA)) is P.IODIDE
    # [M]-. alone resolves to the new profile only through the weak path
    assert P.resolve("auto", _mechs(EA, "[M-H]-")) is P.LUMO_NEG
    assert P.resolve("auto", _mechs("-")) is P.LUMO_NEG


def test_a_positive_run_with_a_stray_electron_attachment_stamp_stays_positive():
    # two weak signatures of opposite polarity: the profile-only stamp is the
    # stray one, so the table resolves as it did before [M]-. was recognised
    assert P.resolve("auto", _mechs(P.EASYIC.detect_adduct, EA)) is P.EASYIC
    assert P.resolve("auto", _mechs(P.EASYIC.detect_adduct, "[M+H]+", "-")) is P.EASYIC


@pytest.mark.parametrize("stamps", [
    (EA,), ("-",), ("[M-H]-", EA), ("-H+", "-"), ("[M-H]-", EA, "-"), ("-H+", "[M-H]-", EA),
])
def test_electron_attachment_selects_the_profile_when_every_stamp_is_its_own(stamps):
    assert P.resolve("auto", _mechs(*stamps)) is P.LUMO_NEG


@pytest.mark.parametrize("stamps", [
    ("[M+H]+", EA), (EA, "[M-H]+"), (EA, "[M+Na]+"), ("[M+H]+", "[M-H]+", "-"),
    (EA, "[M+HBr+Br]-"), ("-", "[M+O2]-"), (EA, "[M+CO3]-"), ("[M-H]-", EA, "-e"), (EA, "[M]-"),
])
def test_electron_attachment_beside_any_other_stamp_resolves_as_before_it_was_mapped(stamps):
    # the release before this profile refused every one of these tables
    with pytest.raises(ValueError, match="could not auto-detect reagent"):
        P.resolve("auto", _mechs(*stamps))


@pytest.mark.parametrize("names", [("NO3", KEY), (KEY, "NO3"), ("NO3_15N", KEY), ("Br", KEY), ("NO3", "Br", KEY)])
def test_a_composed_profile_lists_electron_attachment_as_a_channel_not_an_ion_only_line(names):
    p = P.resolve("+".join(names))
    assert EA in p.adducts and EA not in p.ion_only_channels


def test_a_composition_without_this_profile_keeps_its_ion_only_line():
    assert P.resolve("NO3+Br").ion_only_channels == (EA,)
    assert P.resolve("NO3+NO3_15N").ion_only_channels == (EA,)


# --------------------------------------------------------------------------- the mechanism map
def test_electron_attachment_is_mapped_in_the_standard_notation_and_profile_only():
    from mascope_tools.composition import standard_notation
    assert IO.ADDUCT_TO_MECH[EA] == standard_notation(EA) == EA
    assert IO.MECH_TO_ADDUCT[EA] == EA and IO._mechanism_key("-") == EA
    assert EA in IO.PROFILE_ONLY_ADDUCTS


def test_a_stamp_names_the_channel_for_auto_detect_but_never_detects_it_into_a_run():
    pk = _mechs("[M+NO3]-", EA)
    assert EA in IO.recognised_adducts(pk)
    assert IO.detect_adducts(pk) == ["[M+NO3]-"]
    assert IO.detect_adducts(_mechs(EA)) == ["[M-H]-"]       # the default, not the stamp


def test_an_electron_attachment_match_is_no_mass_error_anchor():
    pk = pd.DataFrame({"mz": [202.0788 * (1 + 1e-6), C.ion_mz("C5H8O4", "[M-H]-") * (1 + 2e-6)],
                       "target_compound_formula": ["C16H10", "C5H8O4"],
                       "ionization_mechanism": [EA, "[M-H]-"]})
    errs = IO.sample_mass_errors(pk)
    assert len(errs) == 1 and errs[0] == pytest.approx(2.0, abs=1e-3)


def test_the_cli_refuses_electron_attachment_as_a_side_channel():
    with pytest.raises(SystemExit, match=r"opens only as a reagent profile's analyte channel"):
        cli._side_channels_arg([EA])
    assert cli._side_channels_arg(["[M+CO3]-"]) == ("[M+CO3]-",)


def test_publish_sends_no_mechanism_for_an_ion_only_row_and_one_for_a_grid_row():
    led = L.new_ledger(pd.DataFrame({"peak_id": ["G", "H", "K"], "mz": [100.0, 101.0, 102.0],
                                     "height": [1e5, 5e4, 1e3]}))
    led["role"] = ["M0", "M0", "iso_child"]
    led["neutral_formula"] = ["C4H4O4", "C4H4O4", None]
    led["adduct"] = [EA, EA, None]
    led["method"] = ["cheminfo+grid:p1", "ion_only:ea", None]
    led["ion_only_of"] = [None, "A", None]
    led["parent_peak_id"] = [None, None, "H"]
    rows, _ = PUB.build_rows(led, intensity_column="height", bands=PUB.DEFAULT_TIER_BANDS,
                             mechanism_ids={EA: "mech-ea"})
    by = {r["sample_peak_id"]: r for r in rows}
    assert by["G"]["ionization_mechanism_id"] == "mech-ea"
    assert by["H"]["ionization_mechanism_id"] is None
    assert by["K"]["ionization_mechanism_id"] is None          # the ion-only row's child


# --------------------------------------------------------------------------- assign.run offline
def _offline(sid, adducts, context, mzs, cfg):
    tbl = pd.DataFrame({"peak_id": [f"p{i}" for i in range(len(mzs))], "mz": mzs,
                        "height": [5e6 / (i + 1) for i in range(len(mzs))]})
    lines: list = []
    out = A.run(sid, context, cfg=cfg, peaks=tbl, adducts=list(adducts), use_cache=False,
                log=lines.append, resolving_power=None)
    return out, lines


def test_an_offline_run_opens_the_channel_and_labels_the_source_ions():
    mzs = [202.0788, 82.02849, 99.9258, 61.98837, 390.27756]
    out, lines = _offline("eneg-run", P.LUMO_NEG.adducts, "lumo-neg", mzs, PCfg.PassConfig())
    assert IO.ADDUCT_TO_MECH[EA] in IO._OFFLINE["eneg-run"][1]
    assert any(f"pre-labeled 3 reagent-cluster peaks ({KEY})" in ln for ln in lines)
    led = out["ledger"].set_index("peak_id")
    assert list(led.loc[["p0", "p1", "p2"], "role"]) == [L.ROLE_REAGENT] * 3
    assert led.loc["p3", "role"] != L.ROLE_REAGENT and led.loc["p4", "role"] != L.ROLE_REAGENT


def test_a_nitrate_run_never_opens_electron_attachment_as_a_side_channel():
    mzs = [C.ion_mz("C5H8O4", "[M+NO3]-"), C.ion_mz("C5H8O4", "[M-H]-"), 140.2]
    out, lines = _offline("eneg-no3", P.NO3.adducts, "ambient-air", mzs,
                          PCfg.PassConfig(side_channels=(EA,)))
    assert out["stats"]["side_channels"] == []
    assert IO.ADDUCT_TO_MECH[EA] not in IO._OFFLINE["eneg-no3"][1]
    assert any("[M]-. skipped (opens only as a profile's analyte channel)" in ln for ln in lines)


# --------------------------------------------------------------------------- the library
def test_library_loads_311_rows_in_four_families_and_ships_as_package_data():
    with open(pkg_data("source_ions", "lumo_neg.csv"), newline="") as fh:
        raw = list(csv.DictReader(fh))
    assert len(raw) == 311
    tab = RG.lumo_neg_table()
    assert len(tab) == 311 and len(RG.build_library(KEY)) == 311
    assert Counter(e["family"] for e in tab) == {"discharge": 175, "metal oxide": 73, "reagent": 58,
                                                 "air plasma": 5}
    assert set(RG.LUMO_NEG_FAMILIES) == {e["family"] for e in tab}


def test_every_chon_row_sits_at_its_formula_mass_and_metal_rows_are_one_per_isotopologue():
    with open(pkg_data("source_ions", "lumo_neg.csv"), newline="") as fh:
        stored = {r["label"]: float(r["mz"]) for r in csv.DictReader(fh)}
    n_chon = 0
    for e in RG.lumo_neg_table():
        d = C.parse_formula(e["ion_formula"].rstrip("-"))
        if set(d) <= {"C", "H", "N", "O"}:
            n_chon += 1
            exact = C.neutral_mass(d) + C.M_E
            assert abs(e["mz"] - exact) / exact * 1e6 < 0.05, e
            # the file stores five decimals
            assert abs(stored[e["label"]] - exact) <= 5.1e-6, e
        else:
            assert e["family"] == "metal oxide" and not RG.predictable_isotopes(e["ion_formula"])
            assert e["mz"] == stored[e["label"]]
    assert n_chon == 311 - 73
    metal = [e for e in RG.lumo_neg_table() if e["family"] == "metal oxide"]
    assert len({e["label"] for e in metal}) == len(metal) == 73
    assert len({round(e["mz"], 5) for e in metal}) == 73


def test_no_protected_analyte_ion_is_within_reach_of_a_library_row():
    lib = [m for _l, m, _f in RG.build_library(KEY)]
    for p in PROTECTED:
        assert min(abs(m - p) / p * 1e6 for m in lib) > 2.5, p
    assert {round(m, 5) for m, _ in RG.PROTECTED_ANALYTE_IONS[KEY]} == {round(p, 5) for p in PROTECTED}


def _ledger(mzs):
    return L.new_ledger(pd.DataFrame({"peak_id": [f"k{i}" for i in range(len(mzs))], "mz": mzs,
                                      "height": [1e6] * len(mzs)}))


def test_label_reagents_labels_the_source_ions_and_leaves_the_analytes():
    led = _ledger([202.0788, 82.0285, 99.9258, 61.98837, 390.27756])
    assert RG.label_reagents(led, KEY, ppm=12.0) == 3
    role = dict(zip(led["peak_id"], led["role"]))
    assert [role[k] for k in ("k0", "k1", "k2")] == [L.ROLE_REAGENT] * 3
    assert role["k3"] == L.ROLE_UNEXPLAINED and role["k4"] == L.ROLE_UNEXPLAINED
    ion = dict(zip(led["peak_id"], led["ion_formula"]))
    assert ion["k0"] == "C16H10-" and ion["k1"] == "C2H2N4-" and ion["k2"] == "CrO3-"


def test_the_label_tolerance_is_capped_at_3_ppm_for_this_library():
    assert RG.LIBRARY_PPM_CAP[KEY] == 3.0
    near, far = 202.0788 * (1 + 2.5e-6), 202.0788 * (1 + 8e-6)      # a neighbour 8 ppm away
    led = _ledger([near, far])
    assert RG.label_reagents(led, KEY, ppm=12.0) == 1
    assert dict(zip(led["peak_id"], led["role"]))["k1"] == L.ROLE_UNEXPLAINED
    # the reclaim and the merge strip read the same cap
    led = _ledger([far])
    led.loc[0, "locked"] = False
    assert RG.reclaim_reagent_clusters(led, KEY, ppm=12.0, log=lambda *a: None)["reagent"] == 0
    merged = pd.DataFrame({"mz": [far], "neutral_formula": ["C16H10"]})
    kept, stripped = RG.strip_reagent_cluster_rows(merged, KEY, log=lambda *a: None)
    assert len(kept) == 1 and len(stripped) == 0
    # other libraries keep the caller's tolerance
    assert RG._label_ppm("Br", 12.0) == 12.0


def test_a_peak_closer_to_a_protected_ion_than_to_the_entry_is_left(monkeypatch):
    entry = 202.0788
    monkeypatch.setitem(RG.PROTECTED_ANALYTE_IONS, KEY, ((entry * (1 + 2e-6), "test ion"),))
    led = _ledger([entry * (1 + 1.5e-6)])          # 1.5 ppm from the entry, 0.5 ppm from the protected ion
    assert RG.label_reagents(led, KEY, ppm=12.0) == 0
    merged = pd.DataFrame({"mz": [entry * (1 + 1.5e-6)], "neutral_formula": ["X"]})
    kept, _ = RG.strip_reagent_cluster_rows(merged, KEY, log=lambda *a: None)
    assert len(kept) == 1
    led = _ledger([entry * (1 + 1.5e-6)])
    led.loc[0, "locked"] = False
    assert RG.reclaim_reagent_clusters(led, KEY, ppm=12.0, log=lambda *a: None)["reagent"] == 0


def test_isotope_satellites_are_predicted_for_chon_rows_only():
    pmz = 99.9258
    led = _ledger([202.0788, 202.0788 + 1.0033548, pmz, pmz + 2.0042458])
    led["height"] = [1e7, 1.7e6, 1e6, 6e3]          # 13C of C16H10 at 17 %; the would-be 18O of CrO3 at 0.6 %
    RG.label_reagents(led, KEY, ppm=12.0)
    assert RG.label_reagent_isotopologues(led, log=lambda *a: None)["iso_reagent"] == 1
    role = dict(zip(led["peak_id"], led["role"]))
    assert role["k1"] == L.ROLE_REAGENT                 # 13C of fluoranthene-.
    assert role["k3"] == L.ROLE_UNEXPLAINED             # no 18O line read off a metal oxide
    assert not RG.predictable_isotopes("CrO3-") and RG.predictable_isotopes("C16H10-")
    assert NA.library_lines("CrO3-") == [] and NA.library_lines("C16H10-")
    # the batch pool's exclusion masses take no 18O line off a metal oxide either
    from peaky.batch import pool15n as PN
    excl = PN.library_masses(KEY)
    assert not any(abs(m - (99.9258 + 2.0042458)) < 1e-4 for m in excl)
    assert any(abs(m - (202.0788 + 1.0033548)) < 1e-3 for m in excl)     # fluoranthene-.'s 13C stays


@pytest.mark.parametrize("adducts, key", [
    (P.LUMO_NEG.adducts, KEY),
    (P.NO3.adducts, None),
    (P.NO3_15N.adducts, None),
    (P.BR.adducts, "Br"),
    (P.IODIDE.adducts, "I"),
    (P.UR.adducts, "urea"),
    (P.EASYIC.adducts, "EasyIC"),
    (P.NH4_15N.adducts, "ammonium15N"),
    (P.PAM.adducts, "propylamine"),
    (list(P.compose([P.NO3, P.BR]).adducts), "Br"),
])
def test_reagent_for_adducts(adducts, key):
    assert RG.reagent_for_adducts(list(adducts)) == key


def test_batch_library_bases():
    lib = RG.batch_library(KEY)
    assert len(lib) == 311 and all(e["charge"] == -1 for e in lib)
    by_fam = {e["label"]: e["family"] for e in RG.lumo_neg_table()}
    added = [e for e in lib if e["basis"] == RG.BASIS_ADDED]
    assert [e["ion_formula"] for e in added] == ["C16H10-"]
    for e in lib:
        fam = by_fam[e["label"]]
        if e["ion_formula"] == "C16H10-":
            continue
        want = RG.BASIS_SOURCE if fam in ("air plasma", "metal oxide") else RG.BASIS_SUSPECTED
        assert e["basis"] == want, e
    assert RG.reagent_class("[C16H10N]- (fluoranthene-derived)", KEY) == RG.BASIS_SUSPECTED
    assert RG.reagent_class("[NO2]- (air plasma)", KEY) == RG.BASIS_SOURCE


# --------------------------------------------------------------------------- the context
def test_the_context_is_ambient_air_with_the_aromatic_end_opened():
    amb, ctx = X.get_context("ambient-air"), X.get_context("lumo-neg")
    assert X.get_context("easyic-") is ctx and X.get_context("electron-capture") is ctx
    assert ctx.label == "lumo-neg" and ctx.polarity == "negative"
    assert ctx.h_to_c == (0.3, amb.h_to_c[1]) and ctx.dbe_to_c == (0.0, 1.0)
    assert ctx.reagent_adducts == ("[M-H]-", EA)
    for f in ("o_to_c", "n_to_c", "max_N", "max_S", "max_P", "max_F", "max_Cl", "max_Br", "max_I",
              "max_Si", "min_C_for", "grid_c_max", "grid_o_max", "pass3_families", "source_solvents",
              "hard_element_budget"):
        assert getattr(ctx, f) == getattr(amb, f), f
    # an aromatic the ambient windows refuse, and the carbon-free acids it keeps
    assert not X.filter_by_context("C16H10O2", "ambient-air")[0]
    assert X.filter_by_context("C16H10O2", "lumo-neg")[0]
    for f in ("HNO3", "SO2", "HBr"):
        assert X.element_budget(f, "lumo-neg") == X.element_budget(f, "ambient-air") == (True, None)


# =========================================================================== repairs
# --------------------------------------------------------------------------- aliases
def test_the_profile_answers_to_its_listed_names_and_no_other():
    want = ("lumo-", "lumo-neg", "easyic-", "easyic-neg", "easyic_neg", "easy-ic-",
            "fluoranthene-", "fluoranthene-anion", "electron-capture")
    assert tuple(P.LUMO_NEG.aliases) == want
    names = {k for k, v in P._BY_ALIAS.items() if v is P.LUMO_NEG}
    assert names == {a.lower() for a in (KEY, *want)}


# --------------------------------------------------------------------------- publish: other profiles unchanged
_ADDUCTS = ["[M+NO3]-", "[M-H]-", EA, "[M+Br]-"]
#: what the release before this profile resolved: every mapped adduct but [M]-., which had no entry
_BEFORE = {IO.ADDUCT_TO_MECH[a]: a for a in _ADDUCTS if a != EA and a in IO.ADDUCT_TO_MECH}


@pytest.mark.parametrize("record", [
    None, {}, {"stats": {}}, {"stats": {"side_channels": []}},
    {"reagent": "NO3"}, {"reagent": "NO3_15N"}, {"reagent": "Br"}, {"reagent": "I"}, {"reagent": "Ur"},
    {"reagent": "EasyIC"}, {"reagent": "NH4_15N"}, {"reagent": "NH4_14N"}, {"reagent": "PAm"},
    {"input": {"reagent": "NO3"}}, {"per_file": [{"side_channels": []}]},
])
def test_publish_resolves_no_electron_attachment_mechanism_for_another_profile(record):
    assert PUB.profile_channels_of(record) == frozenset()
    assert PUB.mechanism_names(_ADDUCTS, profile_channels=PUB.profile_channels_of(record)) == _BEFORE


@pytest.mark.parametrize("record", [
    "LUMO_neg", ["stats"], 3, {"stats": "profile_channels"}, {"stats": [EA]}, {"input": "LUMO_neg"},
    {"per_file": "x"}, {"per_file": [EA]}, {"stats": {"profile_channels": EA}},
    {"reagent": "no-such-reagent"}, {"input": {"reagent": "NO3+no-such"}}, {"reagent": "auto"},
])
def test_publish_reads_a_malformed_or_unknown_record_as_no_channel(record):
    assert PUB.profile_channels_of(record) == frozenset()


@pytest.mark.parametrize("record", [
    {"stats": {"profile_channels": [EA]}},                  # a single sample's manifest
    {"reagent": KEY},                                       # a batch summary
    {"input": {"reagent": KEY}},                            # a batch run_manifest.json
    {"per_file": [{"profile_channels": [EA]}]},             # a batch summary's per-file stats
    {"input": {"reagent": "custom-neg", "profile_channels": [EA]}},   # a --reagent-config run's manifest
    {"input": {"reagent": "NO3+LUMO_neg"}},               # a composed profile, recorded before the key
    {"reagent": "Br+LUMO_neg"},                           # a composed batch summary
])
def test_publish_resolves_electron_attachment_for_this_profile(record):
    assert PUB.profile_channels_of(record) == {EA}
    assert PUB.mechanism_names(_ADDUCTS, profile_channels=PUB.profile_channels_of(record)) == \
        dict(_BEFORE, **{IO.ADDUCT_TO_MECH[EA]: EA})


def _fake_server(monkeypatch):
    """A Mascope stand-in that resolves every mechanism name it is asked for."""
    monkeypatch.setenv("MASCOPE_URL", "http://offline.invalid")
    monkeypatch.setenv("MASCOPE_ACCESS_TOKEN", "offline")
    monkeypatch.setattr(IO, "connect", lambda *a, **k: object())
    asked: list = []

    def _resolve(client, names):
        asked.append(sorted(names))
        return {n: f"mech:{n}" for n in names}
    monkeypatch.setattr(IO, "resolve_mechanism_ids", _resolve)
    return asked


def _relabelled_ledger():
    """A nitrate-run ledger: a cluster commit, an acid, and a commit the radical-anion
    relabel rewrote to [M]-. with an ordinary grid method (cleanup.relabel_radical_anions)."""
    led = L.new_ledger(pd.DataFrame({"peak_id": ["a", "b", "r"], "mz": [194.0307, 131.0350, 138.0197],
                                     "height": [1e6, 5e5, 2e5]}))
    led["role"] = ["M0", "M0", "M0"]
    led["neutral_formula"] = ["C5H8O4", "C5H8O4", "C7H6O3"]
    led["adduct"] = ["[M+NO3]-", "[M-H]-", EA]
    led["method"] = ["cheminfo+grid", "cheminfo+grid", "cheminfo+grid"]
    led["tier"] = ["Assigned", "Assigned", "Candidate"]
    led["sample_item_id"] = "eneg-pub"
    return led


@pytest.mark.parametrize("manifest, want", [
    (None, None),                                          # no record: as before the channel was mapped
    ({"stats": {}}, None),                                 # a nitrate run's manifest
    ({"stats": {"profile_channels": [EA]}}, f"mech:{EA}"),  # an LUMO_neg run's manifest
])
def test_cli_publish_sends_the_mechanism_only_for_the_profile_that_opened_it(tmp_path, monkeypatch, manifest, want):
    asked = _fake_server(monkeypatch)
    path = tmp_path / "eneg-pub_ledger.csv"
    _relabelled_ledger().to_csv(path, index=False)
    argv = ["publish", str(path), "--intensity", "height", "--dry-run", "--out", str(tmp_path / "p.json")]
    if manifest is not None:
        (tmp_path / "eneg-pub_manifest.json").write_text(__import__("json").dumps(manifest))
    cli.cmd_publish(cli.build_parser().parse_args(argv))
    rows = {r["sample_peak_id"]: r for r in __import__("json").loads((tmp_path / "p.json").read_text())["rows"]}
    assert rows["a"]["ionization_mechanism_id"] == "mech:[M+NO3]-"
    assert rows["b"]["ionization_mechanism_id"] == "mech:[M-H]-"
    assert rows["r"]["ionization_mechanism_id"] == want
    assert (EA in asked[0]) is (want is not None)


@pytest.mark.parametrize("reagent, want", [("NO3", None), ("Br", None), ("I", None), (KEY, f"mech:{EA}")])
def test_cli_publish_batch_sends_the_mechanism_only_for_the_profile_that_opened_it(tmp_path, monkeypatch,
                                                                                   reagent, want):
    import json
    _fake_server(monkeypatch)
    run = tmp_path / "run"
    run.mkdir()
    merged = _relabelled_ledger()[["mz", "neutral_formula", "adduct", "tier"]].assign(tier="Assigned")
    merged.to_csv(run / "merged_ledger.csv", index=False)
    (run / "batch_summary.json").write_text(json.dumps({"reagent": reagent, "merged_tiers": {"Assigned": 3}}))
    cli.cmd_publish_batch(cli.build_parser().parse_args(
        ["publish-batch", str(run), "--dry-run", "--out", str(tmp_path / "b.json")]))
    rows = json.loads((tmp_path / "b.json").read_text())["rows"]
    assert [r["ionization_mechanism_id"] for r in rows] == ["mech:[M+NO3]-", "mech:[M-H]-", want]


@pytest.mark.parametrize("prof, want", [(P.LUMO_NEG, [EA]), (P.resolve("NO3+LUMO_neg"), [EA]),
                                        (P.NO3, None), (P.BR, None), (P.EASYIC, None)])
def test_the_run_manifest_records_the_profile_channels_only_when_opened(tmp_path, prof, want):
    from peaky import pipeline as PL
    from peaky.assignment.passes import PassConfig
    from peaky.reporting import provenance as PV
    m = PV.build_manifest(run_dir=str(tmp_path), batch_name="B", dataset="D", sample_ids=["s1"],
                          reagent=prof.name, cfg=PassConfig(), profile_channels=PL._profile_channels(prof))
    assert m["input"].get("profile_channels") == want
    assert ("profile_channels" in m["input"]) is (want is not None)


@pytest.mark.parametrize("inp, want", [
    ({"reagent": "NO3+LUMO_neg", "profile_channels": [EA]}, f"mech:{EA}"),   # composed
    ({"reagent": "custom-neg", "profile_channels": [EA]}, f"mech:{EA}"),       # --reagent-config
    ({"reagent": "NO3+LUMO_neg"}, f"mech:{EA}"),                            # no key: the name resolves
    ({"reagent": "custom-neg"}, None),                                        # unresolvable, no key
    ({"reagent": "NO3"}, None),
])
def test_cli_publish_from_a_batch_folder_reads_the_run_manifest_channels(tmp_path, monkeypatch, inp, want):
    import json
    asked = _fake_server(monkeypatch)
    (tmp_path / "per_file").mkdir()
    path = tmp_path / "per_file" / "eneg-pub_ledger.csv"
    _relabelled_ledger().to_csv(path, index=False)
    (tmp_path / "run_manifest.json").write_text(json.dumps({"input": inp}))
    cli.cmd_publish(cli.build_parser().parse_args(
        ["publish", str(path), "--intensity", "height", "--dry-run", "--out", str(tmp_path / "p.json")]))
    rows = {r["sample_peak_id"]: r for r in json.loads((tmp_path / "p.json").read_text())["rows"]}
    assert rows["r"]["ionization_mechanism_id"] == want
    assert (EA in asked[0]) is (want is not None)


def test_a_run_records_the_profile_channel_it_opened_and_no_other_run_does():
    mzs = [202.0788, C.ion_mz("C5H8O4", "[M-H]-"), 140.2]
    out, _ = _offline("eneg-pc1", P.LUMO_NEG.adducts, "lumo-neg", mzs, PCfg.PassConfig())
    assert out["stats"]["profile_channels"] == [EA]
    out, _ = _offline("eneg-pc2", P.NO3.adducts, "ambient-air", mzs, PCfg.PassConfig())
    assert "profile_channels" not in out["stats"]


# --------------------------------------------------------------------------- the main channel is not minor
def _cfg_for(adducts, **kw):
    cfg = PCfg.PassConfig(**kw)
    cfg.run_adducts = tuple(adducts)
    return cfg


def test_electron_attachment_is_not_a_minor_channel_where_the_profile_lists_it():
    from peaky.assignment.passes import core as PC
    base = PCfg.PassConfig().minor_channels
    assert EA in base
    assert EA not in PC.minor_channels_of(_cfg_for(P.LUMO_NEG.adducts))
    assert set(PC.minor_channels_of(_cfg_for(P.LUMO_NEG.adducts))) == set(base) - {EA}
    for prof in (P.NO3, P.NO3_15N, P.BR, P.IODIDE, P.UR, P.NH4_15N, P.NH4_14N, P.PAM, P.EASYIC):
        assert PC.minor_channels_of(_cfg_for(prof.adducts)) == base, prof.name
    assert PC.minor_channels_of(PCfg.PassConfig()) == base               # nothing stamped
    # the positive source keeps its abstraction channels minor
    assert {"[M-H]+", "[M-CH3]+"} <= set(PC.minor_channels_of(_cfg_for(P.EASYIC.adducts)))


def _ea_rows(score=0.875):
    return [dict(sample_peak_id="p", compound_formula="C16H12O2", ion_formula="C16H12O2-", is_base=True,
                 iso_label="M0", iso_score=None, ion_score=score, compound_score=score, ppm_error=0.1)]


def test_the_arbitration_charges_no_minor_penalty_on_the_profile_channel():
    from peaky.assignment import passes as PS
    eff = {}
    for name, prof in (("neg", P.LUMO_NEG), ("no3", P.NO3)):
        cfg = _cfg_for(prof.adducts, height_cutoff_cps=1.0)
        w = PS.arbitrate(pd.DataFrame(_ea_rows()), cfg)["winners"].iloc[0]
        assert w["adduct"] == EA
        eff[name] = float(w["eff_score"])
    assert eff["neg"] - eff["no3"] == pytest.approx(PCfg.PassConfig().minor_channel_penalty)


def _lone_ea_winner(score=0.75):
    from peaky.assignment import passes as PS
    return {"winners": pd.DataFrame([{
        "peak_id": "m1", "neutral": "C16H12O2", "ion_formula": "C16H12O2-",
        "adduct": PS._mech_to_adduct({"compound_formula": "C16H12O2", "ion_formula": "C16H12O2-"}),
        "ion_score": score, "compound_score": score, "raw_score": score, "eff_score": score,
        "ppm_error": 0.3, "n_iso": 0, "tied": False, "alternatives": []}]), "iso_children": pd.DataFrame()}


@pytest.mark.parametrize("prof, committed", [(P.LUMO_NEG, 1), (P.NO3, 0), (P.BR, 0), (P.IODIDE, 0)])
def test_a_lone_electron_attachment_winner_needs_no_partner_on_its_own_profile(prof, committed):
    from peaky.assignment import passes as PS
    led = L.new_ledger(pd.DataFrame({"peak_id": ["m1"], "mz": [236.0843], "height": [1e4]}))
    w = _lone_ea_winner()
    assert w["winners"].iloc[0]["adduct"] == EA
    s = PS.commit_winners(led, w, pass_no=1, method="cheminfo+grid", context="lumo-neg",
                          cfg=_cfg_for(prof.adducts), lock=False, min_raw_score=0.5)
    assert s["committed"] == committed and s["rejected"]["minor_channel"] == 1 - committed, s


class _ResidualCfg:
    minor_channels = ("[M+CO3]-", "[M+O2]-", EA)
    cal_mu, cal_sigma, cal_z_accept = 0.0, 0.4, 2.0

    def __init__(self, adducts):
        self.run_adducts = tuple(adducts)


@pytest.mark.parametrize("prof, demoted", [(P.LUMO_NEG, 0), (P.NO3, 1), (P.NO3_15N, 1)])
def test_the_residual_demote_reads_the_profile_channel_as_primary(prof, demoted):
    from peaky.assignment import cleanup as CL
    led = pd.DataFrame([dict(role="M0", neutral_formula="C16H12O2", adduct=EA, tier="Assigned",
                             method="residual:series", ppm_error=0.1, isotopologues="[]", commentary="",
                             below_assignability=False)])
    out = CL.demote_speculative_residual(led, _ResidualCfg(prof.adducts), log=lambda *a: None)
    assert out == {"residual_demoted": demoted}
    assert led.loc[0, "tier"] == ("Assigned" if not demoted else "Candidate")


# --------------------------------------------------------------------------- SO2-. / SO3-.
def test_the_sulfur_oxide_radical_anions_commit_on_this_profile():
    so2, so3 = C.ion_mz("SO2", EA), C.ion_mz("SO3", EA)
    assert so2 == pytest.approx(63.96245, abs=2e-5) and so3 == pytest.approx(79.95736, abs=2e-5)
    out, _ = _offline("eneg-so", P.LUMO_NEG.adducts, "lumo-neg", [202.0788, so2, so3, 140.2],
                      PCfg.PassConfig())
    led = out["ledger"].set_index("peak_id")
    for pid, f in (("p1", "SO2"), ("p2", "SO3")):
        assert led.loc[pid, "role"] == L.ROLE_M0 and led.loc[pid, "neutral_formula"] == f
        assert led.loc[pid, "adduct"] == EA and str(led.loc[pid, "method"]).startswith("known:")


def test_the_sulfur_oxides_are_named_plainly():
    from peaky.assignment.passes import directors as D
    atmos = D._known_species("negative", "lumo-neg")["atmospheric"]
    assert (atmos["SO2"], atmos["SO3"]) == ("sulfur dioxide", "sulfur trioxide")


def test_the_name_universe_imports_no_species_of_a_profile_only_channel(monkeypatch):
    from collections import Counter

    from peaky.lists.universe import build as UB

    def _rows():
        return sorted(tuple(sorted((k, str(v)) for k, v in e.items()))
                      for e in UB.imp_registry("reg", None, None, None, Counter()))
    rows = _rows()
    assert not [r for r in rows if dict(r)["formula"] in ("O2S", "O3S")]
    # the universe is the one built without the negative fluoranthene context at all
    monkeypatch.setattr(X, "CONTEXTS", {k: v for k, v in X.CONTEXTS.items() if v.label != "lumo-neg"})
    assert rows == _rows()


def test_the_sulfur_oxides_join_the_known_list_of_this_context_only():
    from peaky.assignment.passes import directors as D
    assert {"SO2", "SO3"} <= D.known_formulas("negative", "lumo-neg")
    for ctx in (None, "ambient-air", "chamber", "indoor-air", "easyic", "uronium"):
        for pol in ("negative", "positive"):
            assert not ({"SO2", "SO3"} & D.known_formulas(pol, ctx)), (pol, ctx)
    # the shared carbon-free allowlist is unchanged
    assert X.element_budget("SO3", "ambient-air") == (False, "no carbon")


# --------------------------------------------------------------------------- the csv loader
_GOOD = "family,label,ion_formula,mz\nreagent,[C16H10]- (fluoranthene),C16H10-,202.07880\n" \
        "metal oxide,[52CrO3]- (metal oxide),CrO3-,99.92580\n"


@pytest.mark.parametrize("bad_row, match", [
    ("reagent,[X] (x),,12.0", r"line 4: empty or unparsable ion formula"),
    ("reagent,[X] (x),C2H?N4-,82.0", r"line 4: empty or unparsable ion formula"),
    ("reagent,[X] (x),12-,82.0", r"line 4: empty or unparsable ion formula"),
    ("metal oxide,[54CrO3]- (x),CrO3-,", r"line 4: missing or non-numeric m/z"),
    ("metal oxide,[54CrO3]- (x),CrO3-,abc", r"line 4: missing or non-numeric m/z"),
    ("reagent,[C16H10]- (fluoranthene),C16H10-,202.0788", r"line 4: duplicate label .*\(first on line 2\)"),
    ("plasma,[X] (x),NO2-,45.99", r"line 4: unknown family 'plasma'"),
])
def test_the_source_table_loader_fails_loudly_with_the_line(tmp_path, bad_row, match):
    p = tmp_path / "t.csv"
    p.write_text(_GOOD + bad_row + "\n")
    with pytest.raises(RG.BadSourceRowError, match=match):
        RG.read_source_table(p)


@pytest.mark.parametrize("bad_row, match", [
    ("air plasma,[CNo]- (x),CNo-,41.99", r"line 4: element\(s\) No .*have no mass"),
    ("metal oxide,[XxO3]- (x),XxO3-,99.9", r"line 4: element\(s\) Xx .*have no mass"),
    ("air plasma,[CrO3]- (x),CrO3-,99.9258", r"line 4: element\(s\) Cr .*have no mass"),
    ("air plasma,[NO2]+ (x),NO2+,45.99345", r"line 4: empty or unparsable ion formula"),
    ("air plasma,[NO2]- (x),NO2--,45.99345", r"line 4: empty or unparsable ion formula"),
    ("air plasma,[NO2]- (x),NO2-.,45.99345", r"line 4: empty or unparsable ion formula"),
    ("air plasma,[NO2]- (x),-NO2-,45.99345", r"line 4: empty or unparsable ion formula"),
    ("air plasma,[NO2]- (x),NO2-,46.00000", r"line 4: stored m/z 46.00000 is \+142\.\d ppm off"),
    ("air plasma,,NO2-,45.99345", r"line 4: empty label"),
    ("air plasma,   ,NO2-,45.99345", r"line 4: empty label"),
    ("reagent, [c16h10]- (FLUORANTHENE) ,C16H10-,202.0788", r"line 4: duplicate label .*\(first on line 2\)"),
    ("reagent,\"[C16H10]- (fluoranthene)\t\",C16H10-,202.0788", r"line 4: duplicate label .*\(first on line 2\)"),
])
def test_the_source_table_loader_refuses_a_bad_row(tmp_path, bad_row, match):
    p = tmp_path / "t.csv"
    p.write_text(_GOOD + bad_row + "\n")
    with pytest.raises(RG.BadSourceRowError, match=match):
        RG.read_source_table(p)


def test_a_stored_mz_within_its_rounding_is_kept_at_the_formula_mass(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(_GOOD + "air plasma,[NO2]- (x),NO2-,45.99347\n")     # 0.4 ppm: within 5
    assert RG.read_source_table(p)[2]["mz"] == pytest.approx(C.neutral_mass({"N": 1, "O": 2}) + C.M_E)


@pytest.mark.parametrize("text, line", [
    (_GOOD + "\n\n" + "air plasma,[X]- (x),XX-,1.0\n", 6),                         # blank lines
    ("family,label,ion_formula,mz\nreagent,\"[C16H10]-\n(fluoranthene)\",C16H10-,202.0788\n"
     "air plasma,[X]- (x),XX-,1.0\n", 4),                                            # a quoted newline
])
def test_the_loader_names_the_real_file_line(tmp_path, text, line):
    p = tmp_path / "t.csv"
    p.write_text(text)
    with pytest.raises(RG.BadSourceRowError, match=rf"line {line}: "):
        RG.read_source_table(p)


def test_the_source_table_loader_reads_a_good_table_and_recomputes_known_masses(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(_GOOD + "reagent,[X] (x),C2H2N4-,\n")      # a CHON row needs no stored m/z
    t = RG.read_source_table(p)
    assert [e["ion_formula"] for e in t] == ["C16H10-", "CrO3-", "C2H2N4-"]
    assert t[1]["mz"] == 99.9258
    assert t[2]["mz"] == pytest.approx(C.neutral_mass({"C": 2, "H": 2, "N": 4}) + C.M_E)


# --------------------------------------------------------------------------- mutants
def test_a_table_whose_only_stamp_is_electron_attachment_is_read_as_no_channel():
    mzs = [C.ion_mz("C5H8O4", "[M-H]-"), 140.2]
    tbl = pd.DataFrame({"peak_id": ["p0", "p1"], "mz": mzs, "height": [5e6, 1e6],
                        "ionization_mechanism": [EA, EA]})
    assert IO.recognised_adducts(tbl) == [EA]
    lines: list = []
    out = A.run("eneg-stamp", "ambient-air", cfg=PCfg.PassConfig(), peaks=tbl, use_cache=False,
                log=lines.append, resolving_power=None)
    assert any("no adducts given and no server match names a known channel" in ln for ln in lines)
    assert EA not in out["stats"].get("carried_channels", []) and "profile_channels" not in out["stats"]


def test_a_carried_channel_never_opens_electron_attachment():
    mzs = [C.ion_mz("C5H8O4", "[M+NO3]-"), C.ion_mz("C5H8O4", "[M-H]-"), 140.2]
    out, _ = _offline("eneg-carry", P.NO3.adducts, "ambient-air", mzs,
                      PCfg.PassConfig(carried_channels=(EA,)))
    assert out["stats"]["carried_channels"] == []
    assert IO.ADDUCT_TO_MECH[EA] not in IO._OFFLINE["eneg-carry"][1]


def test_publish_batch_sends_no_mechanism_for_an_ion_only_merged_row():
    merged = pd.DataFrame({"mz": [138.0197, 139.0270], "neutral_formula": ["C7H6O3", "C7H6O3"],
                           "adduct": [EA, EA], "tier": ["Assigned", "Assigned"],
                           "ion_only_of": [None, "138.0197"]})
    rows, summary = PUB.build_batch_rows(merged, mechanism_ids={EA: "mech-ea"})
    assert [r["ionization_mechanism_id"] for r in rows] == ["mech-ea", None]
    assert summary["resolved_mechanisms"] == 1 and summary["unresolved_adducts"] == {EA: 1}
