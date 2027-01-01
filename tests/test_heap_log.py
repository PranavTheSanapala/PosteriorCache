"""benchmarks/heap_log.py tells memory in use from holes in the heap."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "benchmarks" / "heap_log.py"
pytestmark = pytest.mark.skipif(platform.libc_ver()[0] != "glibc", reason="reads glibc's allocator")

HOLES = """
import heap_log
before = heap_log.look()
blocks = [bytes(2000) for _ in range(10_000)]
full = heap_log.look()
del blocks[::2]  # every other one stays and holds the heap open
holes = heap_log.look()
import json; print(json.dumps([before, full, holes]))
"""


def test_holes_show_up_as_free_and_not_as_used():
    env = os.environ | {"PYTHONPATH": str(SCRIPT.parent)}
    done = subprocess.run([sys.executable, "-c", HOLES], capture_output=True, text=True, env=env, check=True)
    before, full, holes = json.loads(done.stdout)
    assert done.stderr == ""  # the allocator's own report stays out of the log
    assert full["c_used"] - before["c_used"] == pytest.approx(19.3, abs=1)
    assert holes["c_used"] - before["c_used"] == pytest.approx(9.6, abs=1)
    assert holes["c_free"] - full["c_free"] == pytest.approx(9.6, abs=1)


def test_runs_a_module_as_python_m_would(tmp_path):
    (tmp_path / "hello.py").write_text("import sys; print(__name__, sys.argv[1:])")
    done = subprocess.run([sys.executable, SCRIPT, tmp_path / "heap.jsonl", "hello", "--port", "1"],
                          capture_output=True, text=True, check=True, env=os.environ | {"PYTHONPATH": str(tmp_path)})
    assert done.stdout == "__main__ ['--port', '1']\n"
    assert (tmp_path / "heap.jsonl").read_text() == ""
