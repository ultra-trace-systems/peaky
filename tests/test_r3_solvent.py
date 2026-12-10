"""Post-merge rules: plume-solvent clusters from the association model h_cl = k h_P h_S (synthetic)."""
import numpy as np
import pandas as pd
import pytest

from peaky.batch import nonanalyte as NA
from peaky.batch import ratiotest as RT
from peaky.batch import solvent_trace as SV
from peaky.chem import chemistry as C

N = 300
HOURS = np.arange(N) / 10.0
NMP = "C5H9NO"
MP = C.ion_mz("C10H16O", "[M+H]+")
MS = C.ion_mz(NMP, "[M+(CH4N2O)H]+")
MCL = MP + C.neutral_mass(NMP)
MP2 = C.ion_mz("C9H14O2", "[M+H]+")           # a second persistent parent: its real cluster forms the batch's band
MCL2 = MP2 + C.neutral_mass(NMP)
PLUME = (np.arange(N) >= 100) & (np.arange(N) < 140)        # 40 of 300 spectra hold the solvent plume
BG = [f"C{c}H{2 * c}O{o}" for o in (3, 4) for c in range(6, 41)]      # 70 flat persistent Assigned parents
M2 = C.neutral_mass("C9H14O2")
DPL = "C8H18O3"                                                 # a decoy species with the SAME plume profile
EDGE = 100.0


def _ts(model="product", seed=4, k=1e-7, line_role=None, extra_at=(), parent_cv=0.05, second=True, k2=6e-8,
        bg=0, decoy_hits=0, plume_n=40):
    """A FLAT persistent parent (CV 5 %), a solvent ion that is weak outside a 40-spectrum plume,
    and the line at parent + NMP under `model`. A line is recorded only above the noise edge."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    for s in range(N):
        hp = 3e5 * (1 + parent_cv * rng.normal())
        plume = 100 <= s < 100 + plume_n
        hs = (10 ** rng.uniform(5.0, 6.0)) if plume else 10 ** rng.uniform(2.3, 2.9)
        hc = {"product": k * hp * hs, "everywhere": 5e3, "plume_bright": k * hp * hs if plume else 2e3,
              "half_missing": k * hp * hs if (s % 2 == 0) else 0.0}[model] * 10 ** rng.normal(0, 0.02)
        b = dict(sample_item_id=f"s{s}", datetime_utc=t0 + pd.Timedelta(minutes=6 * s), iso_label=None)
        u = dict(role=None, tier=None, ion_formula=None, neutral_formula=None, adduct=None)
        rows.append(dict(b, mz=MP, height=hp, role="M0", tier="Assigned", ion_formula="C10H17O+",
                         neutral_formula="C10H16O", adduct="[M+H]+"))
        rows.append(dict(b, mz=MS, height=hs, role="M0", tier="Assigned", ion_formula="C6H14N3O2+",
                         neutral_formula=NMP, adduct="[M+(CH4N2O)H]+"))
        if hc >= EDGE:
            r = dict(b, **u, mz=MCL, height=hc)
            if line_role == "cluster":
                r.update(role="M0", tier="Assigned", ion_formula="C15H26NO2+", neutral_formula="C10H16O",
                         adduct="[M+(C5H9NO)H]+")
            elif line_role == "covalent":
                r.update(role="M0", tier="Candidate", ion_formula="C15H26NO2+", neutral_formula="C15H25NO2",
                         adduct="[M+H]+")
            rows.append(r)
            for d in extra_at:
                rows.append(dict(b, **u, mz=MCL + d, height=hc))
        if second:
            hp2 = 5e5 * (1 + parent_cv * rng.normal())
            rows.append(dict(b, mz=MP2, height=hp2, role="M0", tier="Assigned", ion_formula="C9H15O2+",
                             neutral_formula="C9H14O2", adduct="[M+H]+"))
            if k2 * hp2 * hs >= EDGE:
                rows.append(dict(b, **u, mz=MCL2, height=k2 * hp2 * hs * 10 ** rng.normal(0, 0.02)))
        # background: flat Assigned parents, each with an ever-present unknown line at parent + C9H14O2
        # (a coincident ion: the decoy-solvent null has lines to test) -- and, for `decoy_hits` of them, a
        # line at parent + DPL that follows parent x DPL's plume (an ion that passes with a WRONG solvent)
        for i, f in enumerate(BG[:bg]):
            mb = C.ion_mz(f, "[M+H]+")
            rows.append(dict(b, mz=mb, height=1e5, role="M0", tier="Assigned", ion_formula="x", neutral_formula=f,
                             adduct="[M+H]+"))
            rows.append(dict(b, **u, mz=mb + M2, height=3e3))
            if i < decoy_hits and 1e-7 * 1e5 * hs >= EDGE:
                rows.append(dict(b, **u, mz=mb + C.neutral_mass(DPL), height=1e-7 * 1e5 * hs))
        if decoy_hits:
            rows.append(dict(b, mz=C.ion_mz(DPL, "[M+H]+"), height=hs, role="M0", tier="Assigned", ion_formula="y",
                             neutral_formula=DPL, adduct="[M+H]+"))
        for q in range(5):
            rows.append(dict(b, **u, mz=50.0 + q, height=EDGE))
    ts = pd.DataFrame(rows)
    merged = pd.DataFrame({"mz": [MP, MS], "neutral_formula": ["C10H16O", NMP], "adduct": ["[M+H]+", "[M+(CH4N2O)H]+"],
                           "tier": ["Assigned", "Assigned"]})
    if second:
        merged.loc[len(merged)] = [MP2, "C9H14O2", "[M+H]+", "Assigned"]
    if line_role == "cluster":
        merged.loc[len(merged)] = [MCL, "C10H16O", "[M+(C5H9NO)H]+", "Assigned"]
    elif line_role == "covalent":
        merged.loc[len(merged)] = [MCL, "C15H25NO2", "[M+H]+", "Candidate"]
    return ts, merged


def _line(tab, n="C10H16O"):
    return tab[tab.neutral_formula == n].iloc[0]


def _measure(model="product", **kw):
    ts, merged = _ts(model, **kw)
    spec, hours = RT.spectrum_index(ts)
    tab, rec = SV.measure(merged, ts, spec, HOURS, sigma_ppm=0.2)
    return merged, tab, rec


def test_association_numbers_of_a_real_cluster_beside_a_flat_parent():
    """The cluster of a FLAT parent (the within-episode gain / parent-CV clauses cannot be met): k is
    recovered, the line is present wherever k h_P h_S stands 3x above the edge and absent in the
    parent-on spectra where the prediction is below edge / 3. With 70 other lines tested against
    decoy solvents and none passing, the rule may create the rows."""
    merged, tab, rec = _measure("product", bg=70)
    r = _line(tab)
    assert r.k == pytest.approx(1e-7, rel=0.1) and r.n_hi == 40 and r.sens == 1.0
    assert r.sens_lb95 == pytest.approx(0.05 ** (1 / 40), abs=1e-3)       # 40 of 40: >= 92.8 % at 95 %
    assert r.n_lo >= 100 and r.fpr == 0.0 and r.k_frac <= SV.K_FRAC_MAX      # the parent-on half of the 260
    assert r.supported and r.accepted and r.line == "unknown trace" and r.status == "supported"
    assert rec["true"] == 2 and rec["decoy_total"] == 0 and rec["n_offsets"] >= 60
    assert rec["k_band"][0] < 6e-8 < 1e-7 < rec["k_band"][1]
    sn = rec["solvent_null"]
    assert sn["measured"] and sn["passes"] == 0 and sn["lines_tested"] >= 70 and "C9H14O2" in sn["decoy_solvents"]
    assert sn["false_share_ub95"] == pytest.approx(NA.poisson_ub(0) / sn["lines_tested"] * rec["lines_tested"] / 2)
    assert sn["false_share_ub95"] <= 0.05 and rec["creates_rows"]
    new = SV.new_rows(merged, tab)
    row = new[(new.adduct == "[M+(C5H9NO)H]+") & (new.neutral_formula == "C10H16O")].iloc[0]
    assert row.tier == "Candidate" and "solvent association" in row.tier_reason
    # contract 1 (v3): a record-made row carries the id of its record, `<type>:<mz_lo>-<mz_hi>:<n>`
    lo, hi = row.evidence_record_id.split(":")[1].split("-")
    assert row.evidence_record_id == r.record_id and row.evidence_record_id.startswith("solvent_association:")
    assert float(lo) < MCL < float(hi) and row.evidence_record_id.endswith(":1") and row.admitted_by == "r3:solvent_cluster"
    assert len(new) == len(merged) + 2
    assert new.loc[new.adduct != "[M+(C5H9NO)H]+", "tier"].tolist() == merged.tier.tolist()


def test_no_row_without_a_decoy_solvent_null_that_holds_five_percent():
    """Shifted positions under-sample coincidences, so the rule also asks how often a line
    at parent + ANOTHER bright species passes. (a) No such line to test: the false share is not
    measured, the lines are supported, NO row is created (evidence only). (b) Three lines pass with a
    decoy plume species: the bound is far above 5 %, no row. The record states the share."""
    merged, tab, rec = _measure("product")
    assert tab.supported.all() and not tab.accepted.any() and not rec["creates_rows"]
    assert not rec["solvent_null"]["measured"] and "decoy-solvent null" in rec["verdict_rows"]
    assert len(SV.new_rows(merged, tab)) == len(merged)
    merged, tab, rec = _measure("product", bg=70, decoy_hits=3)
    sn = rec["solvent_null"]
    assert sn["passes"] == 3 and DPL in sn["decoy_solvents"] and sn["plume_like"] >= 1
    assert sn["false_share"] == pytest.approx(3 / sn["lines_tested"] * rec["lines_tested"] / rec["true"])
    assert sn["false_share_ub95"] > 0.05 and not rec["creates_rows"]
    r = _line(tab)
    assert r.supported and not r.accepted and "false share by decoy solvents about" in r.evidence
    assert len(SV.new_rows(merged, tab)) == len(merged)


def test_support_needs_five_spectra_predicted_high():
    """MIN_HI: a plume of 4 spectra cannot show the sensitivity (4 of 4 bounds it at 47 %): not
    testable, not supported. 5 of 5 (>= 55 % at 95 %) is the minimum that is read."""
    merged, tab, rec = _measure("product", plume_n=4)
    r = _line(tab)
    assert r.n_hi == 4 and np.isnan(r.sens) and not r.testable and not r.supported and r.status.startswith("not testable")
    merged, tab, rec = _measure("product", plume_n=5)
    r = _line(tab)
    assert r.n_hi == 5 and r.sens == 1.0 and r.sens_lb95 == pytest.approx(0.05 ** 0.2, abs=1e-3) and r.supported
    assert SV.MIN_HI == 5 and SV.MIN_LO == 50 and SV.FPR_MAX == 0.02


def test_a_line_seen_in_five_percent_of_the_predicted_low_spectra_is_refuted():
    """FPR_MAX and MIN_LO pinned: seen in 5 % of the spectra where it cannot be -> refuted (2 % is the
    bar); with only 40 such spectra the absence clause is not read at all."""
    hP = np.full(400, 3e5)
    hS = np.where(np.arange(400) < 40, 5e5, 5e2)
    hc = np.where(np.arange(400) < 40, 1e-7 * hP * hS, np.nan)
    hc[40:58] = 500.0                                   # 18 of 360 predicted-low spectra (5 %)
    a = SV.association(hc, hP, hS, np.full(400, EDGE))
    assert a["n_lo"] == 360 and a["fpr"] == pytest.approx(0.05) and a["testable"] and not SV.clauses(a, 5e5)
    hc[40:58] = np.nan
    hc[40:44] = 500.0                                   # 4 of 360 (1.1 %): absent enough
    assert SV.clauses(SV.association(hc, hP, hS, np.full(400, EDGE)), 5e5)
    b = SV.association(hc[:80], hP[:80], hS[:80], np.full(80, EDGE))      # only 40 predicted-low spectra
    assert b["n_lo"] == 40 and np.isnan(b["fpr"]) and not b["testable"]


def test_a_lone_line_has_no_batch_band_and_is_not_supported():
    """One line passing the clauses is no band: its k cannot be cross-checked against the batch."""
    merged, tab, rec = _measure("product", second=False)
    r = _line(tab)
    assert not r.supported and "no k band" in r.status and rec["true"] == 0 and rec["k_band"] is None
    assert len(SV.new_rows(merged, tab)) == len(merged)


def test_an_ion_that_merely_sits_at_the_mass_is_not_a_cluster():
    """Present in every spectrum: there is no spectrum where its prediction is below the noise (no
    absence test), and its k would make the 'cluster' many times its parent."""
    merged, tab, rec = _measure("everywhere")
    r = _line(tab)
    assert not r.supported and (np.isnan(r.fpr) or r.fpr > SV.FPR_MAX) and r.k_frac > SV.K_FRAC_MAX


def test_a_line_seen_where_the_model_says_it_cannot_be_is_not_a_cluster():
    """In the plume it follows the product; outside it sits at 20x the edge where k h_P h_S is far
    below the noise."""
    merged, tab, rec = _measure("plume_bright")
    assert not _line(tab).supported


def test_a_line_missing_where_the_model_says_it_must_be_is_not_a_cluster():
    merged, tab, rec = _measure("half_missing")
    r = _line(tab)
    assert r.sens == pytest.approx(0.5, abs=0.1) and not r.supported


def test_the_rule_is_off_when_decoy_positions_pass_the_same_test():
    """Copies of the line at decoy offsets (plume-confined lines at arbitrary masses): the decoys hit,
    nothing is added and the evidence record says so."""
    ds = NA.clean_offsets(NA.DECOY_DA_WIDE)[:6]
    merged, tab, rec = _measure("product", extra_at=ds, bg=70)
    assert rec["off"] and rec["decoy_total"] == 6 and tab[tab.neutral_formula.isin(["C10H16O", "C9H14O2"])].supported.all()
    assert not tab.accepted.any() and not rec["creates_rows"] and "shifted-position" in rec["verdict_rows"]
    assert len(SV.new_rows(merged, tab)) == len(merged)


def test_a_row_under_its_own_cluster_reading_gets_the_evidence_and_keeps_reading_and_tier():
    """Contract: evidence only. A merged row already read as this cluster receives `solvent_evidence`
    when the test gave an answer; neutral, adduct and tier do not move; the table says what a
    tier-following rule would do."""
    merged, tab, rec = _measure("product", line_role="cluster")
    r = _line(tab)
    assert r.supported and r.line == "merged row (this cluster)" and r.row_tier == "Assigned"
    assert r.tier_if_followed == "parent's tier (Assigned)"
    out, n = SV.annotate(merged, tab)
    assert n == 1
    pd.testing.assert_frame_equal(out[["mz", "neutral_formula", "adduct", "tier"]], merged)
    ev = out.loc[3, "solvent_evidence"]
    assert ev.startswith(SV.EVIDENCE_TYPE) and "per count" in ev and "supported" in ev and "at 95 %" in ev
    assert out.loc[[0, 1, 2], "solvent_evidence"].isna().all()
    # refuted on its own reading (missing in half the spectra where it must be): the record says so
    merged, tab, rec = _measure("half_missing", line_role="cluster")
    out, n = SV.annotate(merged, tab)
    assert n == 1 and "refuted" in out.loc[3, "solvent_evidence"] and "rule in this batch" not in out.loc[3, "solvent_evidence"]
    # not testable on its own reading (a 4-spectrum plume): no record
    merged, tab, rec = _measure("product", line_role="cluster", plume_n=4)
    assert SV.annotate(merged, tab)[1] == 0


def test_a_row_under_another_reading_gets_no_record():
    """No record on a row that carries ANOTHER reading (the first version wrote 520 'not
    supported' records on such rows in one batch). The line stays in the table with `tier_if_followed`."""
    for model in ("product", "everywhere"):
        merged, tab, rec = _measure(model, line_role="covalent")
        r = _line(tab)
        assert r.line == "merged row (another reading)" and r.row_tier == "Candidate"
        out, n = SV.annotate(merged, tab)
        assert n == 0 and "solvent_evidence" not in out.columns
    merged, tab, rec = _measure("product", line_role="covalent")
    assert _line(tab).tier_if_followed == "re-read as this cluster, parent's tier (Assigned)"
    assert len(SV.new_rows(merged, tab)) == len(merged)               # and no row beside it


def test_the_batch_k_band_rejects_an_outlier_efficiency():
    props = [dict(k=k, _clauses=True) for k in (5e-8, 8e-8, 1.2e-7, 2e-5)]
    band = SV._band(props)
    assert [SV._supported(p, band) for p in props] == [True, True, True, False]
    assert SV._band(props[:1]) is None and not SV._supported(props[0], None)  # one line: no band, no support


def test_association_needs_spectra_without_the_plume():
    """Fewer than MIN_LO spectra where the prediction is below the noise: the absence clause cannot be
    read, the line is not supported."""
    hP = np.full(60, 3e5)
    hS = np.full(60, 5e5)
    hc = 1e-7 * hP * hS
    a = SV.association(hc, hP, hS, np.full(60, EDGE))
    assert a["sens"] == 1.0 and np.isnan(a["fpr"]) and not SV.clauses(a, 5e5)
    assert SV.association(np.full(60, np.nan), hP, hS, np.full(60, EDGE)) is None


def test_absence_must_be_explained_by_the_solvent_not_by_the_parent():
    """A parent that switches off in blocks (zero air) with a flat solvent ion: an unrelated ion of the
    sampled air is absent wherever the parent is absent, so 'absent where k h_P h_S is low' holds through
    the PARENT alone. The absence clause counts only spectra with the parent at or above its median:
    none qualifies, the line is not supported."""
    n = 400
    on = (np.arange(n) // 50) % 2 == 0
    hP = np.where(on, 3e5, 3e2)                    # on / off blocks (present in both)
    hS = np.full(n, 6e3)                           # no plume: the solvent ion is flat
    hc = np.where(on, 2e3, np.nan)                 # an air ion: there with the parent, gone with it
    a = SV.association(hc, hP, hS, np.full(n, EDGE))
    assert a["sens"] == 1.0 and a["n_lo"] == 0 and np.isnan(a["fpr"]) and not SV.clauses(a, 6e3)
    # the same line with a real plume beside a steady parent is supported (the first test of this file)
