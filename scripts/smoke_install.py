"""Install the built wheel the way a user would and check that it works.

    python -m build
    python scripts/smoke_install.py dist/posteriorcache-*.whl

The test suite runs from the source tree with every dev dependency present, so
it cannot see a file missing from the wheel or a dependency missing from an
extra. This makes two fresh virtualenvs, one bare and one with ``[gateway]``,
and drives the installed commands: the simulator, then a real gateway process
with the demo and load generator against it, then a clean shutdown.
"""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMANDS = ("bench", "calibrate", "gateway", "loadgen", "compare", "demo")


def make_env(root: Path, name: str, requirement: str) -> Path:
    env = root / name
    venv.create(env, with_pip=True)
    subprocess.run([env / "bin/python", "-m", "pip", "install", "-q", requirement], check=True)
    return env / "bin"


def run(bin_dir: Path, command: str, *args: str, ok: bool = True) -> str:
    # Run outside the checkout, so the source tree cannot stand in for the wheel.
    done = subprocess.run(
        [bin_dir / f"posteriorcache-{command}", *args],
        cwd=bin_dir, capture_output=True, text=True, timeout=120,
    )
    output = done.stdout + done.stderr
    if (done.returncode == 0) != ok or "Traceback" in output:
        sys.exit(f"posteriorcache-{command} {' '.join(args)}: exit {done.returncode}\n{output}")
    return output


def expect(text: str, output: str) -> None:
    if text not in output:
        sys.exit(f"expected {text!r} in:\n{output}")


def check_bare(bin_dir: Path, version: str) -> None:
    expect(version, run(bin_dir, "bench", "--version"))
    expect(version, run(bin_dir, "calibrate", "--version"))
    run(bin_dir, "bench", "--requests", "50")
    for command in ("gateway", "demo"):
        expect("posteriorcache[gateway]", run(bin_dir, command, ok=False))
    print("bare install: simulator runs, gateway commands explain the missing extra")


def check_gateway(bin_dir: Path, version: str) -> None:
    for command in COMMANDS:
        expect(version, run(bin_dir, command, "--version"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [bin_dir / "posteriorcache-gateway", "--upstream", "mock", "--port", str(port)],
        cwd=bin_dir, stdout=subprocess.DEVNULL,  # the access log; errors go to stderr
    )
    try:
        wait_ready(f"{url}/readyz", server)
        expect("never reached the model", run(bin_dir, "demo", "--url", url, "--requests", "40"))
        run(bin_dir, "loadgen", "--base-url", url, "--num-prompts", "8")
        results = Path(bin_dir) / "comparison"
        run(bin_dir, "compare", "--base-url", url, "--requests", "8", "--rounds", "1",
            "--repeats", "0.5", "--max-tokens", "8", "--out", str(results))
        expect("| 50% | gateway | 50% |", (results / "report.md").read_text())
        with urllib.request.urlopen(f"{url}/stats") as reply:
            running = json.load(reply)["version"]
        if running != version:
            sys.exit(f"gateway reports {running}, wheel is {version}")
        server.send_signal(signal.SIGTERM)
        code = server.wait(timeout=30)
        if code not in (0, -signal.SIGTERM):
            sys.exit(f"gateway exited with {code} on SIGTERM")
    finally:
        if server.poll() is None:
            server.kill()
    print("gateway install: served the demo and load generator, shut down cleanly")


def wait_ready(url: str, server: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except OSError:
            time.sleep(0.1)
    sys.exit("gateway did not become ready")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    wheel = Path(sys.argv[1]).resolve(strict=True)
    version = wheel.name.split("-")[1]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor() as pool:
        bare = pool.submit(make_env, Path(tmp), "bare", str(wheel))
        full = pool.submit(make_env, Path(tmp), "gateway", f"{wheel}[gateway]")
        check_bare(bare.result(), version)
        check_gateway(full.result(), version)


if __name__ == "__main__":
    main()
