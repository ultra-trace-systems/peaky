"""Level options are refused before any work on every route, not only the CLI's: a library call
(levels.universe.configure) and the environment route ($PEAKY_LEVEL_OPTIONS, read at import by a batch worker or a
library caller) refuse an unknown key, a retired option and a value outside the one table
(levels.naming.LEVEL_OPTION_VALUES), naming every problem in one message; a known key passes.
A relevel (full and names-only) of a run that recorded an unknown key or a value not as the record writes it is
refused before it writes, in one message that also names every override problem, as the error the command prints
(CalibrationError); a recorded retired option is dropped whatever its value, and recorded.
Synthetic values only; no server, no data."""
import os
import subprocess
import sys

import pytest

from peaky.assignment.levels import naming as NM
from peaky.assignment.levels import universe as UV

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ library call
def test_configure_refuses_an_unknown_level_option_key():
    with pytest.raises(UV.LevelOptionsError, match=r"unknown option\(s\) 'no_such_option'"):
        UV.configure(options={"no_such_option": "on"})


def test_configure_refuses_a_retired_option_at_any_value_and_a_refused_value():
    for val in ("reagent", "open"):
        with pytest.raises(UV.LevelOptionsError, match="cluster_split is retired"):
            UV.configure(options={"cluster_split": val})
    with pytest.raises(UV.LevelOptionsError, match="own_line_open='maybe' refused"):
        UV.configure(options={"own_line_open": "maybe"})


def test_configure_takes_a_known_key_and_the_options_a_relevel_hands_on():
    UV.configure(options={"tof_3c_base": "4b"})
    assert UV.CONFIG["options"] == {"tof_3c_base": "4b"}
    UV.configure(options=NM.options({"tof_3c_base": "4b"}))      # a relevel hands these on
    assert UV.CONFIG["options"]["tof_3c_base"] == "4b" and "cluster_split" not in UV.CONFIG["options"]


# ------------------------------------------------------------------------------------------------ environment route
def _env_read(monkeypatch, text):
    monkeypatch.setenv(UV.ENV_OPTIONS, text)
    UV._from_env()                         # what a spawned worker's import does


@pytest.mark.parametrize("text,why", [
    ("tof_3c_base=4b,no_such_option=on", r"unknown option\(s\) 'no_such_option'"),
    ("cluster_split=open", "cluster_split is retired"),
    ("series_name_hold=maybe", "series_name_hold='maybe' refused"),
    ("tof_3c_base", "'tof_3c_base' is not k=v")])
def test_the_environment_route_refuses_a_bad_value_at_the_first_check(monkeypatch, text, why):
    _env_read(monkeypatch, text)
    with pytest.raises(UV.LevelOptionsError, match=r"\$PEAKY_LEVEL_OPTIONS=.* refused: .*" + why):
        UV.check_env_options()
    with pytest.raises(UV.LevelOptionsError, match=why):       # every read of the options in force
        UV.options_in_force()


def test_a_batch_worker_with_an_unknown_key_stops_at_its_start(monkeypatch, tmp_path):
    from peaky.batch import assign_batch as AB
    _env_read(monkeypatch, "no_such_option=on")
    with pytest.raises(UV.LevelOptionsError, match="no_such_option"):
        AB._worker_init(None, None, {}, None)                     # before any state is set
    with pytest.raises(UV.LevelOptionsError, match="no_such_option"):
        AB.run(out_dir=str(tmp_path / "out"))                    # a library batch call
    assert not (tmp_path / "out").exists()                        # stopped before any work (no folder written)


def test_the_environment_route_takes_a_known_key(monkeypatch):
    _env_read(monkeypatch, "tof_3c_base=4b, own_line_open=OFF")
    UV.check_env_options()
    assert UV.options_in_force() == {"tof_3c_base": "4b", "own_line_open": "OFF"}
    assert NM.options(UV.options_in_force())["own_line_open"] == "off"


def test_configure_replaces_a_refused_environment(monkeypatch):
    """The CLI sets or clears the variable and configures; its settings stand, not the refused environment's."""
    _env_read(monkeypatch, "no_such_option=on")
    UV.configure()
    UV.check_env_options()
    assert UV.options_in_force() is None


def test_a_fresh_process_with_an_unknown_key_fails_before_any_work_and_a_known_key_passes(tmp_path):
    code = ("from peaky.assignment.levels import universe as UV\n"
            "UV.check_env_options()\n"
            "print('options', UV.options_in_force())\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PEAKY_")}
    env["PYTHONPATH"] = os.pathsep.join([REPO, env.get("PYTHONPATH", "")])
    env["PEAKY_UNIVERSE_DIR"] = str(tmp_path)

    def go(text):
        return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                              env=dict(env, PEAKY_LEVEL_OPTIONS=text))

    bad = go("tof_3c_base=4b,no_such_option=on")
    assert bad.returncode != 0 and "LevelOptionsError" in bad.stderr and "no_such_option" in bad.stderr
    assert "options" not in bad.stdout
    good = go("tof_3c_base=4b")
    assert good.returncode == 0, good.stderr
    assert "options {'tof_3c_base': '4b'}" in good.stdout


# ------------------------------------------------------------------------------------------------ the options in force
def test_the_batch_summary_and_the_levels_read_the_options_through_the_check(monkeypatch):
    """batch_summary.level_options (assign_batch._universe_summary) and a source's options (source.level_options_of)
    read the options in force through options_in_force: a refused environment raises there too, a known key is
    read."""
    from types import SimpleNamespace

    from peaky.assignment.levels import source as SRC
    from peaky.batch import assign_batch as AB
    src = SimpleNamespace(main=None, level_options={})
    _env_read(monkeypatch, "no_such_option=on")
    with pytest.raises(UV.LevelOptionsError, match="no_such_option"):
        AB._universe_summary()
    with pytest.raises(UV.LevelOptionsError, match="no_such_option"):
        SRC.level_options_of(src)
    _env_read(monkeypatch, "tof_3c_base=4b")
    assert AB._universe_summary()["level_options"]["tof_3c_base"] == "4b"
    assert SRC.level_options_of(src)["tof_3c_base"] == "4b"


# ------------------------------------------------------------------------------------------------ relevel of a record
def _names_only(tmp_path, recorded, name, **kw):
    """relevel --names-only (calfile.rename_run) of a synthetic finished run that recorded ``recorded``."""
    from peaky.assignment import calfile as CF
    from tests.test_relevel_universe import _bundle, _run
    (tmp_path / name).mkdir()
    bundle, rp, _ = _bundle(tmp_path / name)
    run = _run(tmp_path / name, summary={"evidence_levels": {}, "level_options": recorded})
    out = tmp_path / name / "out"
    lines = []
    rec = CF.rename_run(run, out_dir=str(out), universe=bundle, universe_roles=rp, log=lines.append, **kw)
    return rec, out, lines


def _read(out):
    import json
    return (json.load(open(out / "batch_summary.json")),
            json.load(open(out / "run_manifest.json"))["relevel"])


@pytest.mark.parametrize("val", ["open", "reagent", "anything"])
def test_names_only_drops_a_recorded_retired_option_whatever_its_value_and_records_it(tmp_path, val):
    from peaky.assignment import calfile as CF
    want = {"cluster_split": {"recorded": val, "how": CF.RETIRED_DROPPED}}
    rec, out, lines = _names_only(tmp_path, {"cluster_split": val, "tof_3c_base": "4b"}, "kept")
    summ, man = _read(out)
    assert rec["level_options_retired"] == want
    assert summ["relevel"]["level_options_retired"] == want and man["level_options_retired"] == want
    assert summ["level_options"]["tof_3c_base"] == "4b"
    assert "cluster_split" not in summ["level_options"] and "cluster_split" not in man["level_options"]
    assert any(f"recorded retired level option(s) dropped (no rule read them): cluster_split={val!r}" in ln
               for ln in lines)
    rec, out, lines = _names_only(tmp_path, {"tof_3c_base": "4b"}, "none")
    summ, man = _read(out)
    assert "level_options_retired" not in rec and "level_options_retired" not in man
    assert not any("retired" in ln for ln in lines)


@pytest.mark.parametrize("opts,why", [
    ({"tof_3c_base": "4b", "typo_key": "x"}, r"recorded: unknown option\(s\) 'typo_key'"),
    ({"own_line_open": "maybe"}, r"recorded: level option own_line_open='maybe' refused: it takes on or off"),
    ({"rule": "legasy"}, r"recorded: level option rule='legasy' refused: it takes universe or legacy"),
    ("tof_3c_base=4b", r"recorded: level_options 'tof_3c_base=4b' is not a mapping")])
def test_names_only_refuses_a_recorded_unknown_key_or_bad_value_before_writing(tmp_path, opts, why):
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError, match=r"level options refused: .*" + why):
        _names_only(tmp_path, opts, "bad")
    assert not (tmp_path / "bad" / "out").exists()


def test_names_only_takes_an_override_and_records_it_normalised(tmp_path):
    rec, out, _ = _names_only(tmp_path, {"tof_3c_base": "4a"}, "ov", level_options={"tof_3c_base": " 4B "})
    summ, man = _read(out)
    assert summ["level_options"]["tof_3c_base"] == "4b"
    assert man["level_option_overrides"] == {"tof_3c_base": {"recorded": "4a", "now": "4b"}}


def _full_relevel(tmp_path, monkeypatch, level_options, name, **kw):
    """A full relevel (calfile.relevel_run) of a finished synthetic batch; ``level_options`` (None: as the batch
    recorded them; a callable: applied to the recorded ones) replaces the recorded options."""
    import json

    from peaky.assignment import calfile as CF
    from tests.test_tier_calibration_input import _run as finished_batch
    run = tmp_path / name
    finished_batch(run, monkeypatch)
    sp = run / "batch_summary.json"
    s0 = json.load(open(sp))
    if level_options is not None:
        lo = level_options(s0["level_options"]) if callable(level_options) else level_options
        json.dump(dict(s0, level_options=lo), open(sp, "w"))
    out = tmp_path / (name + "_rl")
    lines = []
    rec = CF.relevel_run(str(run), None, out_dir=str(out), log=lines.append, **kw)
    return s0, rec, out, lines


def test_a_new_run_records_no_retired_option_and_its_relevel_none_either(tmp_path, monkeypatch):
    """(1) a new run's batch_summary.level_options carries every live option, normalised, and no retired one; its
    relevel drops nothing, records no drop and writes none either."""
    s0, rec, out, lines = _full_relevel(tmp_path, monkeypatch, None, "run")
    assert s0["level_options"] == NM.LEVEL_OPTIONS_DEFAULT
    summ, man = _read(out)
    assert "cluster_split" not in summ["level_options"] and "cluster_split" not in man["level_options"]
    assert "level_options_retired" not in rec and "level_options_retired" not in man
    assert not any("retired" in ln for ln in lines)


def test_a_full_relevel_drops_a_recorded_retired_option_and_records_it_in_the_manifest(tmp_path, monkeypatch):
    from peaky.assignment import calfile as CF
    s0, rec, out, lines = _full_relevel(tmp_path, monkeypatch, lambda lo: dict(lo, cluster_split="reagent"), "run")
    want = {"cluster_split": {"recorded": "reagent", "how": CF.RETIRED_DROPPED}}
    summ, man = _read(out)
    assert rec["level_options_retired"] == want
    assert summ["relevel"]["level_options_retired"] == want and man["level_options_retired"] == want
    assert "cluster_split" not in summ["level_options"]
    assert any("recorded retired level option(s) dropped (no rule read them): cluster_split='reagent'" in ln
               for ln in lines)


@pytest.mark.parametrize("opts,why", [
    ({"typo_key": "x"}, r"recorded: unknown option\(s\) 'typo_key'"),
    ({"tof_3c_base": "9z"}, r"recorded: level option tof_3c_base='9z' refused: it takes 4a or 4b")])
def test_a_full_relevel_refuses_a_recorded_unknown_key_or_bad_value_before_writing(tmp_path, monkeypatch,
                                                                                    opts, why):
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError, match=why):
        _full_relevel(tmp_path, monkeypatch, opts, "bad")
    assert not (tmp_path / "bad_rl").exists()


# ------------------------------------------------------------------------------------------------ one message
def test_one_relevel_message_names_every_recorded_and_given_problem(tmp_path):
    """Recorded and override problems together, in one CalibrationError; a recorded retired key is dropped, not
    named."""
    from peaky.assignment import calfile as CF
    summ = {"universe": None, "level_options": {"cluster_split": "reagent", "typo": "x", "rule": "legasy",
                                                "hc0_g6": "whatever"}}
    with pytest.raises(CF.CalibrationError) as e:
        CF.universe_for_relevel(summ, spec="none", options={"other_typo": "1", "tof_3c_base": "9z",
                                                            "cluster_split": "open"})
    msg = str(e.value)
    for part in ("recorded: unknown option(s) 'typo'", "recorded: level option rule='legasy' refused",
                 "recorded: level option hc0_g6='whatever' refused: it takes require or ignore",
                 "given: unknown option(s) 'other_typo'", "given: level option cluster_split='open' refused",
                 "given: level option tof_3c_base='9z' refused: it takes 4a or 4b"):
        assert part in msg, part
    assert "recorded: level option cluster_split" not in msg


def test_a_recorded_value_not_as_the_record_writes_it_is_refused_unless_an_override_replaces_it():
    """A recorded '4A' was read by the recorded run as not-4a (the base compared exactly): a relevel does not
    silently read it as 4a; an override of that option replaces it."""
    from peaky.assignment import calfile as CF
    summ = {"universe": None, "level_options": {"tof_3c_base": "4A"}}
    with pytest.raises(CF.CalibrationError, match=r"recorded: level option tof_3c_base='4A' refused"):
        CF.universe_for_relevel(summ, spec="none")
    got = CF.universe_for_relevel(summ, spec="none", options={"tof_3c_base": "4b"})
    assert got["level_options"]["tof_3c_base"] == "4b"
    assert got["level_option_overrides"] == {"tof_3c_base": {"recorded": "4A", "now": "4b"}}


@pytest.mark.parametrize("key,val,rec", [("cluster_partner_min_r", "1", "1.0"),
                                         ("cluster_partner_min_r", "0.90", "0.9"),
                                         ("own_line_open", "ON", "on")])
@pytest.mark.parametrize("route", ["relevel", "names_only"])
def test_a_recorded_value_in_range_but_not_as_written_says_so(tmp_path, key, val, rec, route):
    """A recorded value its row takes, but not as a run records it, is refused saying that (and how a run writes
    it), not what the option takes: the value is in range, its spelling is what the record cannot have."""
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError) as e:
        if route == "relevel":
            CF.universe_for_relevel({"universe": None, "level_options": {key: val}}, spec="none")
        else:
            _names_only(tmp_path, {key: val}, "bad")
    msg = str(e.value)
    assert (f"recorded: level option {key}={val!r} refused: recorded value {val!r} is not written as a run "
            f"records it ({rec!r})") in msg
    assert "it takes" not in msg
    assert not (tmp_path / "bad" / "out").exists()
    # as a run writes it, the same value is taken; an override of the option replaces it
    got = CF.universe_for_relevel({"universe": None, "level_options": {key: rec}}, spec="none")
    assert got["level_options"][key] == rec
    got = CF.universe_for_relevel({"universe": None, "level_options": {key: val}}, spec="none",
                                  options={key: val})
    assert got["level_options"][key] == rec


@pytest.mark.parametrize("text,parts", [
    ("cluster_split=open,typo=1", ["unknown option(s) 'typo'", "level option cluster_split='open' refused"]),
    ("typo=1,cluster_split=open", ["unknown option(s) 'typo'", "level option cluster_split='open' refused"]),
    ("rule=legasy,tof_3c_base=9z,bare", ["'bare' is not k=v", "rule='legasy' refused: it takes universe or legacy",
                                         "tof_3c_base='9z' refused: it takes 4a or 4b"]),
    ("tof_3c_base=4b,tof_3c_base=4a", ["level option tof_3c_base given twice ('4b', '4a')"])])
def test_the_cli_and_the_environment_name_every_problem_in_one_message(monkeypatch, text, parts):
    from types import SimpleNamespace

    from peaky import cli
    with pytest.raises(SystemExit) as e:
        cli._level_options_arg(SimpleNamespace(level_options=text))
    msg = str(e.value)
    assert msg.startswith("[level-options] ")
    _env_read(monkeypatch, text)
    with pytest.raises(UV.LevelOptionsError) as e2:
        UV.check_env_options()
    for p in parts:
        assert p in msg and p in str(e2.value), p
    # the same problems in the same order on both routes
    assert msg[len("[level-options] "):] == str(e2.value).split(" refused: ", 1)[1]


def test_the_cli_relevel_prints_a_bad_recorded_value_without_a_traceback(tmp_path, capsys):
    """`peaky relevel --names-only` of a run that recorded a refused value exits with the [relevel] message (the
    CalibrationError the command prints), before anything is written."""
    from peaky import cli
    from tests.test_relevel_universe import _run
    run = _run(tmp_path, summary={"evidence_levels": {}, "level_options": {"own_line_open": "maybe", "x": "1"}})
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        cli.main(["relevel", run, "--out", str(out), "--names-only"])
    msg = str(e.value)
    assert msg.startswith("[relevel] level options refused: ")
    assert "own_line_open='maybe'" in msg and "unknown option(s) 'x'" in msg
    assert not out.exists()


# ------------------------------------------------------------------------------------------------ one table
#: the rows of the one table that are lists of words (the others are ranges: naming.OptionRange)
WORD_ROWS = sorted(k for k, v in NM.LEVEL_OPTION_VALUES.items() if not isinstance(v, NM.OptionRange))
RANGE_ROWS = sorted(k for k, v in NM.LEVEL_OPTION_VALUES.items() if isinstance(v, NM.OptionRange))


def test_one_table_covers_every_level_option_and_its_default():
    assert set(NM.LEVEL_OPTION_VALUES) == set(NM.LEVEL_OPTIONS_DEFAULT)
    for k in WORD_ROWS:
        vals = NM.LEVEL_OPTION_VALUES[k]
        assert NM.LEVEL_OPTIONS_DEFAULT[k] in vals, k
        assert all(v == v.strip().lower() for v in vals), k
    for k in RANGE_ROWS:                     # a range row takes its default as recorded
        row = NM.LEVEL_OPTION_VALUES[k]
        d = NM.LEVEL_OPTIONS_DEFAULT[k]
        assert d in row and row.value(d) == d, k
    assert RANGE_ROWS == ["cluster_partner_min_points", "cluster_partner_min_r"]
    assert NM.LEVEL_OPTION_VALUES["hc0_rownull"] == tuple(__import__(
        "peaky.assignment.levels.hc0", fromlist=["x"]).ROW_NULL_READINGS)
    assert set(NM.ON_OFF_OPTIONS) == {k for k, v in NM.LEVEL_OPTION_VALUES.items() if v == ("on", "off")}


@pytest.mark.parametrize("key", WORD_ROWS)
def test_every_option_takes_its_values_any_case_and_records_them_normalised(key):
    for v in NM.LEVEL_OPTION_VALUES[key]:
        assert NM.options({key: f" {v.upper()} "})[key] == v
        assert UV.check_options({key: v}) == {key: v}
    with pytest.raises(UV.LevelOptionsError, match=rf"level option {key}='bogus' refused: it takes "):
        NM.options({key: "bogus"})
    with pytest.raises(UV.LevelOptionsError, match=rf"level option {key}='bogus' refused"):
        UV.configure(options={key: "bogus"})


@pytest.mark.parametrize("key,val", [
    ("cluster_partner_min_r", "0"), ("cluster_partner_min_r", "1.5"), ("cluster_partner_min_r", "x"),
    ("cluster_partner_min_r", "０.９"), ("cluster_partner_min_r", "0_9"), ("cluster_partner_min_r", "inf"),
    ("cluster_partner_min_r", "nan"), ("cluster_partner_min_points", "2"), ("cluster_partner_min_points", "3.5"),
    ("cluster_partner_min_points", "x"), ("cluster_partner_min_points", "1000001"),
    ("cluster_partner_min_points", "1" + "0" * 23), ("cluster_partner_min_points", "٣٠")])
def test_a_range_row_refuses_a_value_outside_its_range(key, val):
    """cluster_partner_min_r takes an ASCII number in (0, 1], cluster_partner_min_points an integer from 3 to
    1000000: a value outside is refused by the one table like any other, naming the option, the value and the range."""
    want = f"level option {key}={val!r} refused: it takes {NM.LEVEL_OPTION_VALUES[key].takes}"
    assert NM.option_problems({key: val}) == [want]
    with pytest.raises(UV.LevelOptionsError) as e:
        NM.options({key: val})
    assert str(e.value) == want
    with pytest.raises(UV.LevelOptionsError, match=rf"level option {key}="):
        UV.configure(options={key: val})


@pytest.mark.parametrize("key,val,rec", [
    ("cluster_partner_min_r", "0.9", "0.9"), ("cluster_partner_min_r", "1", "1.0"),
    ("cluster_partner_min_r", " 0.950 ", "0.95"), ("cluster_partner_min_points", "3", "3"),
    ("cluster_partner_min_points", "30", "30"), ("cluster_partner_min_points", " 040 ", "40")])
def test_a_range_row_takes_a_value_in_its_range_and_records_it_as_its_row_writes_it(key, val, rec):
    assert NM.option_problems({key: val}) == []
    assert NM.options({key: val})[key] == rec
    assert UV.check_options({key: val}) == {key: val}
    assert NM.option_problems({key: rec}, recorded=True) == []
    # a recorded value not as options() writes it was read as something else: refused
    assert (NM.option_problems({key: val}, recorded=True) == []) is (val == rec)


def test_every_problem_is_named_in_one_message_the_numeric_options_included():
    from types import SimpleNamespace

    from peaky import cli
    with pytest.raises(SystemExit) as e:
        cli._level_options_arg(SimpleNamespace(level_options="cluster_partner_min_r=0,cluster_partner_min_points=2,"
                                                             "row_open=maybe,cluster_partner_r=pearson"))
    msg = str(e.value)
    assert msg.startswith("[level-options] ") and msg.count(" refused: ") == 4
    for part in ("row_open='maybe' refused: it takes on or off",
                 "cluster_partner_r='pearson' refused: it takes cm or raw",
                 "cluster_partner_min_r='0' refused: it takes a number in (0, 1]",
                 "cluster_partner_min_points='2' refused: it takes an integer from 3 to 1000000"):
        assert part in msg, part


def test_the_cli_help_names_every_option_with_its_values():
    import argparse

    from peaky import cli
    p = argparse.ArgumentParser()
    cli._add_universe_flags(p, assign=False)
    h = next(a.help for a in p._actions if a.dest == "level_options")
    for k, vals in NM.LEVEL_OPTION_VALUES.items():
        want = f"{k}=<{vals.takes}>" if isinstance(vals, NM.OptionRange) else f"{k}={'|'.join(vals)}"
        assert want in h, k


# ------------------------------------------------------------------------------------------------ spelling probes
@pytest.mark.parametrize("text,want", [
    ("tof_3c_base=4b,,", {"tof_3c_base": "4b"}),
    ("tof_3c_base=4B", {"tof_3c_base": "4B"}),
    ("row_open=OFF, hc0_rownull=R_TW", {"row_open": "OFF", "hc0_rownull": "R_TW"})])
def test_probe_cli_texts_taken(text, want):
    from types import SimpleNamespace

    from peaky import cli
    got = cli._level_options_arg(SimpleNamespace(level_options=text))
    assert got == want
    assert all(NM.options(got)[k] == v.lower() for k, v in want.items())


@pytest.mark.parametrize("text,why", [
    ("cluster_split=open", "level option cluster_split='open' refused: cluster_split is retired"),
    ("Cluster_Split=open", "unknown option(s) 'Cluster_Split'"),
    (" cluster_split =open", "level option cluster_split='open' refused: cluster_split is retired"),
    ("CLUSTER_SPLIT=reagent", "unknown option(s) 'CLUSTER_SPLIT'"),
    ("tof_3c_base=4b,tof_3c_base=4a", "level option tof_3c_base given twice"),
    ("=4b", "unknown option(s) ''"),
    ("rule=legasy", "level option rule='legasy' refused: it takes universe or legacy"),
    ("tof_3c_base=9z", "level option tof_3c_base='9z' refused: it takes 4a or 4b"),
    ("tof_3c_base==4b", "level option tof_3c_base='=4b' refused"),
    ("hc0_g6=whatever", "level option hc0_g6='whatever' refused: it takes require or ignore"),
    ("inpass_listed=nope", "level option inpass_listed='nope' refused: it takes active or all"),
    ("tof_3c_base=4b;row_open=off", "level option tof_3c_base='4b;row_open=off' refused")])
def test_probe_cli_and_env_texts_refused(monkeypatch, text, why):
    from types import SimpleNamespace

    from peaky import cli
    with pytest.raises(SystemExit) as e:
        cli._level_options_arg(SimpleNamespace(level_options=text))
    assert why in str(e.value)
    _env_read(monkeypatch, text)
    with pytest.raises(UV.LevelOptionsError) as e2:
        UV.options_in_force()
    assert why in str(e2.value)


@pytest.mark.parametrize("lo,retired", [(None, {}), ({}, {}), ({"cluster_split": "open"}, {"cluster_split": "open"}),
                                        ({"cluster_split": "Open"}, {"cluster_split": "Open"}),
                                        ({"cluster_split": " open"}, {"cluster_split": " open"}),
                                        ({"cluster_split": None}, {"cluster_split": None})])
def test_probe_recorded_options_taken(lo, retired):
    from peaky.assignment import calfile as CF
    got = CF.universe_for_relevel({"universe": None, "level_options": lo}, spec="none")
    assert {k: v["recorded"] for k, v in got["level_options_retired"].items()} == retired
    assert got["level_options"] == NM.LEVEL_OPTIONS_DEFAULT and got["level_option_overrides"] == {}


@pytest.mark.parametrize("lo,why", [
    ({"cluster_split": "reagent", "typo": "x"}, "recorded: unknown option(s) 'typo'"),
    ({"Cluster_Split": "open"}, "recorded: unknown option(s) 'Cluster_Split'"),
    ({"competitors_scope": "union"}, "recorded: unknown option(s) 'competitors_scope'"),
    ("tof_3c_base=4b", "recorded: level_options 'tof_3c_base=4b' is not a mapping"),
    (["x"], "recorded: level_options ['x'] is not a mapping"),
    ({"rule": "legasy"}, "recorded: level option rule='legasy' refused"),
    ({"own_line_open": "maybe"}, "recorded: level option own_line_open='maybe' refused")])
def test_probe_recorded_options_refused(lo, why):
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError) as e:
        CF.universe_for_relevel({"universe": None, "level_options": lo}, spec="none")
    assert why in str(e.value)
    assert "cluster_split" not in str(e.value)


@pytest.mark.parametrize("ov,why", [({"Cluster_Split": "open"}, "given: unknown option(s) 'Cluster_Split'"),
                                    ({"cluster_split": None}, "given: level option cluster_split=None refused"),
                                    ({"typo": "x"}, "given: unknown option(s) 'typo'")])
def test_probe_relevel_overrides_refused(ov, why):
    from peaky.assignment import calfile as CF
    with pytest.raises(CF.CalibrationError) as e:
        CF.universe_for_relevel({"universe": None, "level_options": {}}, spec="none", options=ov)
    assert why in str(e.value)
