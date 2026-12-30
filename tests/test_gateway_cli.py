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
