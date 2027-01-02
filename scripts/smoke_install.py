"""Install the built wheel the way a user would and check that it works.

    python -m build
    python scripts/smoke_install.py dist/softmaxx-*.whl

The test suite runs from the source tree with every dev dependency present, so
it cannot see a file missing from the wheel or a dependency missing from an
extra. This makes two fresh virtualenvs, one bare and one with ``[gateway,pdf]``,
and drives the installed commands: the simulator, then a real gateway process
with the demo, load generator and a PDF against it, then a clean shutdown.
"""

from __future__ import annotations

import base64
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from pdf_files import make_pdf

COMMANDS = ("bench", "calibrate", "gateway", "loadgen", "compare", "demo", "estimate")


def make_env(root: Path, name: str, requirement: str) -> Path:
    env = root / name
    venv.create(env, with_pip=True)
    subprocess.run([env / "bin/python", "-m", "pip", "install", "-q", requirement], check=True)
    return env / "bin"


def run(bin_dir: Path, command: str, *args: str, ok: bool = True) -> str:
    # Run outside the checkout, so the source tree cannot stand in for the wheel.
    done = subprocess.run(
        [bin_dir / f"softmaxx-{command}", *args],
        cwd=bin_dir, capture_output=True, text=True, timeout=120,
    )
    output = done.stdout + done.stderr
    if (done.returncode == 0) != ok or "Traceback" in output:
        sys.exit(f"softmaxx-{command} {' '.join(args)}: exit {done.returncode}\n{output}")
    return output


def expect(text: str, output: str) -> None:
    if text not in output:
        sys.exit(f"expected {text!r} in:\n{output}")


def check_bare(bin_dir: Path, version: str) -> None:
    expect(version, run(bin_dir, "bench", "--version"))
    expect(version, run(bin_dir, "calibrate", "--version"))
    run(bin_dir, "bench", "--requests", "50")
    for command in ("gateway", "demo"):
        expect("softmaxx[gateway]", run(bin_dir, command, ok=False))
    print("bare install: simulator runs, gateway commands explain the missing extra")


def check_gateway(bin_dir: Path, version: str) -> None:
    for command in COMMANDS:
        expect(version, run(bin_dir, command, "--version"))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [bin_dir / "softmaxx-gateway", "--upstream", "mock", "--read-pdfs", "--port", str(port)],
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
        with urllib.request.urlopen(f"{url}/dashboard/dashboard.js") as reply:
            expect("/stats", reply.read().decode())
        send_pdf(url)
        with urllib.request.urlopen(f"{url}/stats") as reply:
            stats = json.load(reply)
        running = stats["version"]
        if stats["pdfs"]["read"] != 1:
            sys.exit(f"the PDF was not read: {stats['pdfs']}")
        if running != version:
            sys.exit(f"gateway reports {running}, wheel is {version}")
        server.send_signal(signal.SIGTERM)
        code = server.wait(timeout=30)
        if code not in (0, -signal.SIGTERM):
            sys.exit(f"gateway exited with {code} on SIGTERM")
    finally:
        if server.poll() is None:
            server.kill()
    print("gateway install: served the demo, load generator and a PDF, shut down cleanly")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def send_pdf(url: str) -> None:
    data = "data:application/pdf;base64," + base64.b64encode(make_pdf("Pay in 30 days.")).decode()
    part = {"type": "file", "file": {"filename": "terms.pdf", "file_data": data}}
    body = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [part]}]}
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30):
        pass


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
        full = pool.submit(make_env, Path(tmp), "gateway", f"{wheel}[gateway,pdf]")
        check_bare(bare.result(), version)
        check_gateway(full.result(), version)


if __name__ == "__main__":
    main()
