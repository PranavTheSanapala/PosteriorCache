"""Keep docs/index.html honest: its demo, its numbers and its links."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from softmaxx.gateway.response_cache import ResponseCache

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")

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
        for cache, seen in zip(caches, in_browser, strict=True):
            if cache.get(key, category) is not None:
                expected = "hit"
            else:
                expected = "stored" if cache.put(key, {}, category) else "skipped"
            assert seen == expected, (key, now)
    assert caches[1].misses < caches[0].misses


def test_results_match_the_files_they_cite():
    block = re.search(r'<script type="application/json" id="data">(.*?)</script>', PAGE, re.S)
    results = json.loads(block.group(1))
    assert results
    for r in results:
        source = (ROOT / r["src"]).read_text(encoding="utf-8")
        assert len(r["proof"]) == len(r["rows"])
        for (_, value), proof in zip(r["rows"], r["proof"], strict=True):
            assert proof in source, f"{r['title']}: {proof!r} is no longer in {r['src']}"
            shown = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", proof)}
            assert value in shown, f"{r['title']}: {value} is not in {proof!r}"


def test_links_into_the_repo_exist():
    paths = re.findall(r"softmaxx/blob/main/([\w./-]+)", PAGE)
    assert paths
    assert [p for p in paths if not (ROOT / p).exists()] == []
    ids = set(re.findall(r'id="([\w-]+)"', PAGE))
    assert set(re.findall(r'href="#([\w-]+)"', PAGE)) <= ids


def test_request_log_totals_match_its_rows():
    text = (ROOT / "docs" / "demo-log.js").read_text(encoding="utf-8")
    log = json.loads(text[text.index("{") : text.rindex("}") + 1])
    rows = log["rows"]
    assert log["requests"] == len(rows)
    assert log["backend_calls"] == sum(r["how"] == "miss" for r in rows)
    assert {r["how"] for r in rows} <= {"hit", "semantic", "miss"}
