"""Console-script wrappers shared by every ``softmaxx-*`` command.

The simulator has no dependencies, but the gateway, the demo, the estimate and the load
generator need the ``gateway`` extra. Without it their imports fail with a
traceback that names some transitive package, so these wrappers turn that into
the one line the user needs.
"""

from __future__ import annotations

import argparse
from importlib import import_module

from . import __version__

# Not on PyPI, so the hint has to name the repository.
INSTALL_HINT = (
    "pip install 'softmaxx[gateway] @ "
    "git+https://github.com/PranavTheSanapala/softmaxx'"
)

# Top-level modules that the ``gateway`` extra installs.
GATEWAY_MODULES = frozenset(
    {"anyio", "fastapi", "httpx", "multipart", "python_multipart", "starlette", "tomli", "uvicorn"}
)


def add_version_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--version", action="version", version=f"softmaxx {__version__}")


def _run(module: str) -> None:
    try:
        import_module(f"softmaxx.{module}").main()
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").partition(".")[0]
        if missing not in GATEWAY_MODULES:
            raise  # a bug of ours, keep the traceback
        raise SystemExit(
            f"This command needs the gateway extra ({missing} is not installed).\n"
            f"Install it with: {INSTALL_HINT}"
        ) from None


def gateway() -> None:
    _run("gateway.__main__")


def demo() -> None:
    _run("demo")


def loadgen() -> None:
    _run("loadgen")


def compare() -> None:
    _run("compare")


def estimate() -> None:
    _run("estimate")
