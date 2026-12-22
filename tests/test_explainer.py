"""The browser demo must follow the Python cache."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from posteriorcache.gateway.response_cache import ResponseCache

ROOT = Path(__file__).resolve().parent.parent

REPLAY = """
const { Cache, traffic, THRESHOLD, HORIZON } = require(process.argv[1]);
const next = traffic(0.4, 3), lru = new Cache(6, false), ours = new Cache(6, true), log = [];
for (let i = 0; i < 1500; i++) {
  const q = next();
  log.push([q.key, q.category, q.now, lru.request(q), ours.request(q)]);
}
console.log(JSON.stringify({ THRESHOLD, HORIZON, log }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_demo_matches_the_python_cache():
    out = subprocess.run(
        ["node", "-e", REPLAY, str(ROOT / "docs" / "explainer-sim.js")],
        capture_output=True, text=True, check=True,
    )
    run = json.loads(out.stdout)
    now = 0.0
    caches = [
        ResponseCache(6, admission_threshold=t, horizon=run["HORIZON"], clock=lambda: now)
        for t in (None, run["THRESHOLD"])
    ]
    for key, category, now, *in_browser in run["log"]:
        for cache, seen in zip(caches, in_browser):
            if cache.get(key, category) is not None:
                expected = "hit"
            else:
                expected = "stored" if cache.put(key, {}, category) else "skipped"
            assert seen == expected, (key, now)
    assert caches[1].misses < caches[0].misses
