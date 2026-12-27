"""The proofs in verified/ are about a model, so these tie the Python cache to that model.

AnTT checks that the model gives what verified/src/Traces.antt says. Here we check that the file
still is what the Python cache does, so a change of its behaviour fails until the model follows.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

VERIFIED = Path(__file__).resolve().parents[1] / "verified"


@pytest.fixture(scope="module")
def traces():
    spec = importlib.util.spec_from_file_location("verified_traces", VERIFIED / "traces.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_python_still_matches_the_checked_traces(traces):
    assert traces.antt() == (VERIFIED / "src" / "Traces.antt").read_text(encoding="utf-8")


def test_python_still_matches_the_rattle_trace(traces):
    assert traces.rattle() == (VERIFIED / "rattle" / "src" / "trace.rt").read_text(encoding="utf-8")


def test_traces_reach_the_hard_cases(traces):
    """A trace that never fills the cache or pins anything would say little."""
    steps = [(capacity, s) for seed, capacity, n in traces.CASES for s in traces.record(seed, capacity, n)]
    assert any(s.matched for _, s in steps)
    assert any(s.held for _, s in steps)
    # Every block pinned, so that a prompt doesn't fit.
    assert any(len(s.after) == c and s.after and all(n for _, n in s.after) for c, s in steps)
    # Blocks shared by requests that run at once.
    assert any(n > 1 for _, s in steps for _, n in s.after)
    # Evictions: a block leaves the cache.
    for seed, capacity, n in traces.CASES[2:]:
        names = [{name for name, _ in s.after} for s in traces.record(seed, capacity, n)]
        assert any(before - after for before, after in zip(names, names[1:], strict=False)), seed
