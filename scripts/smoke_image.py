"""Run the container image the way a user would and check that it works.

    docker build -t softmaxx .
    python scripts/smoke_image.py softmaxx

What only the image can get wrong: the user it runs as, where that user can write,
the extras it was built with, and whether a stopped container saves its cache.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_install import expect, free_port, send_pdf, wait_ready


def docker(*args: str, ok: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120)
    output = done.stdout + done.stderr
    if (done.returncode == 0) != ok:
        sys.exit(f"docker {' '.join(args)}: exit {done.returncode}\n{output}")
    return output


@contextmanager
def gateway(image: str, volume: str, *flags: str):
    """A running gateway on the mock model; stopping it has to be clean."""
    name, port = f"softmaxx-smoke-{uuid.uuid4().hex[:8]}", free_port()
    # Read-only and without privileges, as a locked-down cluster would run it.
    server = subprocess.Popen(
        ["docker", "run", "--rm", "--name", name, "--read-only", "--cap-drop", "ALL",
         "-p", f"127.0.0.1:{port}:8080", "-v", f"{volume}:/data", "-e", "SOFTMAXX_UPSTREAM=mock",
         image, "softmaxx-gateway", "--host", "0.0.0.0", "--port", "8080", *flags],
        stdout=subprocess.DEVNULL,  # the access log; errors go to stderr
    )
    try:
        wait_ready(f"http://127.0.0.1:{port}/readyz", server)
        yield f"http://127.0.0.1:{port}"
        docker("stop", "--time", "30", name)
        if code := server.wait(timeout=30):
            sys.exit(f"the container exited with {code} when stopped")
    finally:
        if server.poll() is None:
            subprocess.run(["docker", "kill", name], capture_output=True)


def ask(url: str) -> str:
    body = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "Hours?"}]}
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        return reply.headers["X-Softmaxx"]


def check(image: str, volume: str) -> None:
    uid = docker("run", "--rm", image, "id", "-u").strip()
    if uid == "0":
        sys.exit("the image runs as root")
    version = docker("run", "--rm", image, "softmaxx-gateway", "--version").split()[-1]
    expect("--upstream", docker("run", "--rm", image, ok=False))  # says what is missing

    flags = ("--cache-snapshot", "cache.jsonl", "--batch-state-dir", "batches",
             "--read-pdfs", "--semantic-threshold", "0.95")
    with gateway(image, volume, *flags) as url:
        ask(url)
        expect("hit", ask(url))
        send_pdf(url)
        with urllib.request.urlopen(f"{url}/stats") as reply:
            stats = json.load(reply)
        if stats["pdfs"]["read"] != 1:
            sys.exit(f"the PDF was not read: {stats['pdfs']}")
        expect(version, stats["version"])
    with gateway(image, volume, *flags) as url:
        expect("hit", ask(url))
    print(f"{image} is {version}: runs as user {uid} on a read-only disk, stops cleanly, "
          "and a new container answers from the cache the last one saved")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    volume = f"softmaxx-smoke-{uuid.uuid4().hex[:8]}"
    try:
        check(sys.argv[1], volume)
    finally:
        subprocess.run(["docker", "volume", "rm", "-f", volume], capture_output=True)


if __name__ == "__main__":
    main()
