import sys

import pytest

from posteriorcache import __version__, calibrate, cli, entrypoints


@pytest.mark.parametrize("main", [cli.main, calibrate.main])
def test_simulator_commands_print_the_version(main, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"posteriorcache {__version__}"


@pytest.mark.parametrize("command", ["gateway", "demo", "loadgen", "compare"])
def test_gateway_commands_print_the_version(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [command, "--version"])
    with pytest.raises(SystemExit) as exc:
        getattr(entrypoints, command)()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"posteriorcache {__version__}"


def _fail_import(name):
    def fake(module):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    return fake


def test_missing_extra_names_the_install_command(monkeypatch):
    monkeypatch.setattr(entrypoints, "import_module", _fail_import("fastapi.responses"))
    with pytest.raises(SystemExit) as exc:
        entrypoints.gateway()
    assert "fastapi is not installed" in exc.value.code
    assert entrypoints.INSTALL_HINT in exc.value.code


def test_other_import_errors_keep_their_traceback(monkeypatch):
    monkeypatch.setattr(entrypoints, "import_module", _fail_import("posteriorcache.typo"))
    with pytest.raises(ModuleNotFoundError):
        entrypoints.demo()


def test_running_gateway_reports_its_version():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    with TestClient(create_app(MockBackend(time_scale=0))) as client:
        assert client.get("/stats").json()["version"] == __version__
        assert client.get("/openapi.json").json()["info"]["version"] == __version__
        assert f'posteriorcache_build_info{{version="{__version__}"}} 1' in client.get("/metrics").text
