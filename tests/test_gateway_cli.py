"""What someone sees who runs ``softmaxx-gateway`` for the first time."""

import pytest

from softmaxx.gateway import __main__ as cli
from softmaxx.gateway.short_help import COMMON


def printed(capsys, *argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(list(argv))
    assert exc.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_is_one_screen_of_flags_that_exist(flag, capsys):
    out = printed(capsys, flag)
    assert len(out.splitlines()) <= 50
    assert max(map(len, out.splitlines())) <= 90
    known = {option for action in cli.build_parser()._actions for option in action.option_strings}
    for section, flags in COMMON.items():
        assert f"\n{section}:\n" in out
        assert set(flags) <= known
        assert all(f"  {option} " in out for option in flags)
    assert "--help-all" in out


def test_help_shows_the_real_defaults(capsys):
    out = printed(capsys, "--help")
    assert "port to listen on (default: 8080)" in out
    assert "seconds an answer is kept (default: 3600)" in out


def test_help_all_has_every_flag(capsys):
    out = printed(capsys, "--help-all")
    config_only = {"--tenant-caps", "--tenant-limits"}
    for action in cli.build_parser()._actions:
        for option in set(action.option_strings) - config_only:
            assert option in out


@pytest.fixture
def started(monkeypatch):
    """The upstreams of the gateways that ``main`` went on to serve."""
    served = []
    monkeypatch.delenv("SOFTMAXX_UPSTREAM", raising=False)
    monkeypatch.setattr(cli, "build_app", lambda args: args.upstream)
    monkeypatch.setattr(cli, "serve", lambda app, **kwargs: served.append(app))
    return served


def test_without_a_model_server_it_asks_for_one(started, monkeypatch):
    for value in (None, ""):  # compose files pass an unset variable on as ""
        if value is not None:
            monkeypatch.setenv("SOFTMAXX_UPSTREAM", value)
        with pytest.raises(SystemExit) as exc:
            cli.main([])
        assert "--upstream http://localhost:8000/v1" in exc.value.code
        assert "--upstream mock" in exc.value.code
    assert started == []


def test_an_upstream_without_a_scheme_is_refused_at_the_start(started):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--upstream", "http://a:8000/v1,localhost:8000/v1"])
    assert "--upstream localhost:8000/v1" in exc.value.code
    assert started == []


def test_the_upstream_can_come_from_flag_variable_or_file(started, monkeypatch, tmp_path, capsys):
    config = tmp_path / "gateway.toml"
    config.write_text('upstream = "http://file:8000/v1"\n')
    cli.main(["--config", str(config)])
    monkeypatch.setenv("SOFTMAXX_UPSTREAM", "http://variable:8000/v1")
    cli.main([])
    assert "made up" not in capsys.readouterr().err
    cli.main(["--upstream", "mock"])
    assert "made up" in capsys.readouterr().err
    assert started == ["http://file:8000/v1", "http://variable:8000/v1", "mock"]


def test_a_profile_fills_in_what_neither_flag_nor_file_sets(tmp_path):
    config = tmp_path / "gateway.toml"
    config.write_text("batch_concurrency = 40\n")
    plain = cli.parse_args([])
    assert (plain.batch_concurrency, plain.upstream_timeout) == (16, 600)

    batch = cli.PROFILES["batch"]
    args = cli.parse_args(["--profile", "batch"])
    assert {key: getattr(args, key) for key in batch} == batch
    args = cli.parse_args(["--profile", "batch", "--config", str(config)])
    assert (args.batch_concurrency, args.upstream_timeout) == (40, batch["upstream_timeout"])
    args = cli.parse_args(["--profile", "batch", "--config", str(config), "--batch-concurrency", "8"])
    assert args.batch_concurrency == 8


def test_a_profile_can_be_named_in_the_file(tmp_path, capsys):
    config = tmp_path / "gateway.toml"
    config.write_text('profile = "batch"\n')
    assert cli.parse_args(["--config", str(config)]).batch_concurrency == 128
    config.write_text('profile = "bacth"\n')
    with pytest.raises(SystemExit):
        cli.parse_args(["--config", str(config)])
    assert "unknown profile 'bacth'" in capsys.readouterr().err


def test_every_profile_sets_real_flags():
    known = {action.dest for action in cli.build_parser()._actions}
    assert all(set(settings) <= known for settings in cli.PROFILES.values())
