"""A carried-over reagent's clusters are read where the batch found them (PassConfig.carried_*): a TOF batch whose
probe locates another reagent's clusters in its own spectra (batch.tofaxis.carryover -- NO3- in a bromide or iodide
batch, whether a second reagent or ambient HNO3 put it there) hands them to every file's pass 0, which scores the
located readings on that channel -- no known species there (a bromide cluster's 81Br twin passes for a chlorinated
known species' 37Cl line). No organic pass opens the channel, and a located-only formula is never committed on the
run's own channels. Synthetic, offline."""
import json

import pandas as pd
from mascope_tools.composition.heuristic_filter import predict_isotopes
from mascope_tools.composition.heuristic_filter import anchor_on_monoisotopic

from peaky import ledger as L
from peaky import passes as P
from peaky.assignment import assign as A
from peaky.assignment.passes import config as PCfg
from peaky.assignment.passes import directors as PD
from peaky.batch import tofaxis as TA
from peaky.chem import chemistry as CH
from peaky.chem import contexts as XC
from tests.test_known_ion_kids import _ledger, _row
from tests.test_tof_vote_carryover import _probe

AIR = XC.get_context("ambient-air")
OXA, TFA = "C2H2O4", "C2HF3O2"
CARRIED = (("[M+NO3]-",), ((OXA, "[M+NO3]-", "oxalic acid (C2 diacid)"), (TFA, "[M+NO3]-", "trifluoroacetic acid")))


# --------------------------------------------------------------------------- the probe's readings
def test_the_probe_names_the_clusters_it_located_and_runs_on_any_nitrate_free_negative_reagent():
    co = TA.carryover(_probe(), "Br")
    assert co["readings"][0] == ["C2H2O4", "[M+NO3]-", ""] and len(co["readings"]) == 4
    assert TA.probe_extra("Br") is not None and TA.probe_extra("I") is not None   # an iodide batch too
    assert TA.probe_extra("NO3") is None and TA.probe_extra("NO3_15N") is None    # a nitrate channel of its own
    assert TA.probe_extra("Ur") is None and TA.probe_extra("no such reagent") is None


# --------------------------------------------------------------------------- pass 0
CP = "C10H18Cl4"                                  # a registry chlorinated paraffin, not a located reading


def _scored():
    mz = {k: CH.ion_mz(n, a) for k, (n, a) in dict(oxn=(OXA, "[M+NO3]-"), oxb=(OXA, "[M+Br]-"),
                                                   tfn=(TFA, "[M+NO3]-"), cpn=(CP, "[M+NO3]-")).items()}
    rows = pd.DataFrame([_row(OXA, "C2H2NO7-", "M0", "oxn", mz["oxn"], base=True, mech="mNO3"),
                         _row(OXA, "C2H2BrO4-", "M0", "oxb", mz["oxb"], base=True, mech="mBr"),
                         _row(TFA, "C2HF3NO5-", "M0", "tfn", mz["tfn"], base=True, mech="mNO3"),
                         _row(CP, "C10H18Cl4NO3-", "M0", "cpn", mz["cpn"], base=True, mech="mNO3"),
                         _row(CP, "C10H18Cl4NO3-", "37Cl", "c1", mz["cpn"] + 1.99705, base=False, mech="mNO3"),
                         _row(CP, "C10H18Cl4NO3-", "37Cl2", "c2", mz["cpn"] + 3.9941, base=False, mech="mNO3")])
    return rows, _ledger([(k, m, 2e4) for k, m in mz.items()] + [("c1", mz["cpn"] + 1.99705, 2.6e4),
                                                                  ("c2", mz["cpn"] + 3.9941, 1.3e4)])


def test_pass0_commits_the_located_readings_on_the_carried_channel_and_nothing_else_there():
    rows, led = _scored()
    seen = {}

    def score(client, sid, formulas, mechanism_ids=None):
        seen.update(formulas=set(formulas), mech=list(mechanism_ids))
        return rows[rows.compound_formula.isin(formulas) & rows.mechanism_id.isin(mechanism_ids)]
    cfg = P.PassConfig(height_cutoff_cps=100.0, mechanism_ids=["mBr", "mH"], carried_channels=CARRIED[0],
                       carried_readings=CARRIED[1], carried_mechanism_ids=["mNO3"])
    out = P.run_pass0_known(None, "SID", led, AIR, cfg, ["[M+Br]-", "[M-H]-"], score_fn=score, log=lambda *a: None)
    assert OXA in seen["formulas"] and seen["mech"] == ["mBr", "mH", "mNO3"]
    by = led.set_index("peak_id")
    assert by.at["oxn", "method"] == f"known:{PD.CARRIED_FAMILY}" and by.at["oxn", "adduct"] == "[M+NO3]-"
    assert "oxalic acid" in by.at["oxn", "commentary"]
    assert by.at["tfn", "method"] == f"known:{PD.CARRIED_FAMILY}"     # TFA: located, so read as the batch's find
    assert L.role_of(led, "cpn") == L.ROLE_UNEXPLAINED                 # a known species not located: never there
    assert L.role_of(led, "oxb") == L.ROLE_UNEXPLAINED                 # a located-only formula on [M+Br]-: never
    assert out["carried"] == 2


def test_without_a_resolved_carried_channel_pass0_is_unchanged():
    rows, led = _scored()
    seen = {}

    def score(client, sid, formulas, mechanism_ids=None):
        seen.update(formulas=set(formulas), mech=list(mechanism_ids))
        return rows[rows.compound_formula.isin(formulas) & rows.mechanism_id.isin(mechanism_ids)]
    cfg = P.PassConfig(height_cutoff_cps=100.0, mechanism_ids=["mBr", "mH"], carried_channels=CARRIED[0],
                       carried_readings=CARRIED[1])                   # no mechanism resolved for it
    P.run_pass0_known(None, "SID", led, AIR, cfg, ["[M+Br]-", "[M-H]-"], score_fn=score, log=lambda *a: None)
    assert OXA not in seen["formulas"] and seen["mech"] == ["mBr", "mH"]
    assert all(L.role_of(led, k) == L.ROLE_UNEXPLAINED for k in ("oxn", "oxb", "tfn", "cpn"))


# --------------------------------------------------------------------------- an offline bromide run
def _lines(ion, start):
    mzs, ints, _ = anchor_on_monoisotopic(*predict_isotopes(ion, -1))
    return [{"peak_id": f"{start}_{i}", "mz": float(m), "height": float(h / ints[0] * 2e5), "area": float(h / ints[0] * 2e5),
             "signal_to_noise": float(h / ints[0] * 2e5 / 30.0)} for i, (m, h) in enumerate(zip(mzs, ints))
            if h / ints[0] * 2e5 >= 300]


def _spectrum():
    ions = {"oxn": "C2H2NO7", "tfn": "C2HF3NO5", **{f"a{n}": f"C{n}H{2 * n - 2}BrO4" for n in range(4, 12)}}
    return pd.DataFrame([r for k, ion in ions.items() for r in _lines(ion, k)]).sort_values("mz").reset_index(drop=True)


def _run(sid, carried: bool):
    kw = dict(carried_channels=CARRIED[0], carried_readings=CARRIED[1]) if carried else {}
    cfg = PCfg.PassConfig(height_cutoff_cps=100, **kw)
    res = A.run(sid, context="ambient-air", cfg=cfg, peaks=_spectrum(), adducts=["[M+Br]-", "[M-H]-"],
                use_cache=False, scoring="tof", reagent_n_relabel=False, log=lambda *a: None)
    return res, cfg


def test_an_offline_bromide_run_reads_the_carried_channel_in_pass0_and_nowhere_else():
    res, cfg = _run("carried-on", True)
    led, st = res["ledger"], res["stats"]
    assert st["carried_channels"] == ["[M+NO3]-"]
    assert cfg.carried_mechanism_ids and not set(cfg.carried_mechanism_ids) & set(cfg.mechanism_ids or [])
    m0 = led[led["role"] == "M0"]
    nit = m0[m0["adduct"] == "[M+NO3]-"]
    assert set(nit["neutral_formula"]) == {OXA, TFA}
    assert nit["method"].astype(str).str.startswith("known:").all()    # pass 0's, no organic pass's
    off, _ = _run("carried-off", False)
    om0 = off["ledger"][off["ledger"]["role"] == "M0"]
    assert off["stats"]["carried_channels"] == [] and not (om0["adduct"] == "[M+NO3]-").any()
    json.dumps(st["carried_channels"])
