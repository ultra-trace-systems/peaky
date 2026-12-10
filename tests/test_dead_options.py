"""Dead options removed or refused: the level option cluster_split (read by no rule), the PassConfig field
require_iso_for_high (read by nothing; confidence_label always needs n_iso >= 1 for High). The prescan's element
flags and constrain_ranges are covered in tests/test_isotopes.py. Synthetic values only."""
import dataclasses
from types import SimpleNamespace

import pytest

from peaky.assignment import calfile as CF
from peaky.assignment import passes as P
from peaky.assignment.passes import core as PC
from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import universe as UV


# ------------------------------------------------------------------------------------------------ cluster_split
def test_cluster_split_is_no_level_option_and_no_record_writes_it():
    assert "cluster_split" not in NM.LEVEL_OPTIONS_DEFAULT and "cluster_split" not in NM.LEVEL_OPTION_VALUES
    assert set(NM.RETIRED_OPTIONS) == {"cluster_split"}
    assert "cluster_split" not in NM.options()                     # batch_summary.level_options of a new run


@pytest.mark.parametrize("val", ["open", "reagent", "anything"])
def test_options_refuses_cluster_split_at_any_value(val):
    with pytest.raises(UV.LevelOptionsError, match=rf"level option cluster_split='{val}' refused: cluster_split is "
                                                   r"retired \(no rule reads it"):
        NM.options({"cluster_split": val, "tof_3c_base": "4b"})


@pytest.mark.parametrize("val", ["open", "reagent"])
def test_the_cli_refuses_cluster_split_before_the_run(val):
    from peaky import cli
    with pytest.raises(SystemExit, match=rf"\[level-options\] level option cluster_split='{val}' refused: "
                                         r"cluster_split is retired"):
        cli._level_options_arg(SimpleNamespace(level_options=f"row_open=on,cluster_split={val}"))
    assert cli._level_options_arg(SimpleNamespace(level_options="row_open=off")) == {"row_open": "off"}


def test_the_cli_help_no_longer_offers_cluster_split():
    import argparse

    from peaky import cli
    p = argparse.ArgumentParser()
    cli._add_universe_flags(p, assign=False)
    h = next(a.help for a in p._actions if a.dest == "level_options")
    assert "cluster_split=open" not in h and "cluster_split is retired and refused" in h


def test_option_problems_lets_every_live_option_through():
    assert NM.option_problems(None) == [] and NM.option_problems(dict(NM.LEVEL_OPTIONS_DEFAULT)) == []
    assert NM.option_problems({"cluster_split": "reagent"}) == [
        "level option cluster_split='reagent' refused: cluster_split is retired (no rule reads it; the cluster split "
        "is always open)"]


@pytest.mark.parametrize("val", ["open", "reagent", "anything", "Open", " open", None, 3])
def test_a_relevel_drops_a_recorded_cluster_split_whatever_its_value(val):
    """No rule ever read or checked the recorded value, so no value ever changed a level: a relevel drops it and
    records the drop (the record and log of relevel_run and rename_run: tests/test_level_options_refused.py); the
    relevel's own options no longer carry it."""
    got = CF.universe_for_relevel({"universe": None, "level_options": {"cluster_split": val, "tof_3c_base": "4b"}},
                                  spec="none")
    assert "cluster_split" not in got["level_options"] and got["level_options"]["tof_3c_base"] == "4b"
    assert got["level_option_overrides"] == {}
    assert got["level_options_retired"] == {"cluster_split": {"recorded": val, "how": CF.RETIRED_DROPPED}}
    none = CF.universe_for_relevel({"universe": None, "level_options": {"tof_3c_base": "4b"}}, spec="none")
    assert none["level_options_retired"] == {}                     # nothing recorded: nothing dropped


def test_a_relevel_override_naming_cluster_split_is_refused():
    with pytest.raises(CF.CalibrationError, match=r"given: level option cluster_split='open' refused: cluster_split "
                                                  r"is retired"):
        CF.universe_for_relevel({"universe": None, "level_options": {"cluster_split": "open"}}, spec="none",
                                options={"cluster_split": "open"})


def test_a_stored_review_that_saw_cluster_split_stays_live_after_the_record_drops_it(tmp_path):
    """reporting.reviews compares seen.level_options without the retired options: a review stored while the run
    recorded cluster_split=open still applies on the relevel that no longer records it; any live option moved still
    makes it stale."""
    from peaky.reporting import reviews as RV
    from tests.test_review_log import _copy, _rev, _run, _summ
    run = _run(tmp_path)
    store = str(tmp_path / "store")
    seen = {"rule_level": "4b", "universe_version": "t.1", "roles_sha256": "r",
            "level_options": {"tof_3c_base": "4a", "cluster_split": "open"}}
    RV.add(run, _rev(seen=seen), store=store)
    kept = _copy(tmp_path, run, "kept")
    _summ(kept, level_options={"tof_3c_base": "4a"})              # the relevel's record: no cluster_split
    r = RV.reported(kept, store=store).iloc[0]
    assert not bool(r.stale) and r.reported_level == "3c"
    moved = _copy(tmp_path, run, "moved")
    _summ(moved, level_options={"tof_3c_base": "4b"})
    r = RV.reported(moved, store=store).iloc[0]
    assert bool(r.stale) and r.reported_level == "4b"


# ------------------------------------------------------------------------------------------------ require_iso_for_high
def test_require_iso_for_high_is_no_pass_config_field():
    assert "require_iso_for_high" not in {f.name for f in dataclasses.fields(P.PassConfig)}
    with pytest.raises(TypeError):
        P.PassConfig(require_iso_for_high=False)


def test_high_still_needs_an_observed_isotope_line():
    cfg = P.PassConfig()
    assert PC.confidence_label(0.99, 0.0, 1, False, cfg).startswith("High")
    assert PC.confidence_label(0.99, 0.0, 0, False, cfg) == "Good"


def test_an_old_manifest_naming_require_iso_for_high_still_rebuilds():
    from peaky.io import replay as RP
    kw = RP.rebuild_run_args({"config": {"require_iso_for_high": False, "tau_high": 0.91}}, {})
    assert kw["cfg"].tau_high == 0.91 and not hasattr(kw["cfg"], "require_iso_for_high")
