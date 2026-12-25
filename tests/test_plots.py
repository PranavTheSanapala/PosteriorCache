import xml.etree.ElementTree as ET
from itertools import pairwise

import pytest

from posteriorcache.plots import bar_chart, clean, line_chart, nice_ticks, number, parse_tables

DOC = """# Results

Intro text | not a table.

| policy | hit % / p99 | note |
|---|---:|---|
| LRU | 16.2 / 463 | base |
| **LFU** | 25.5 / 1,423 | best |

Between.

| a | b |
|---|---|
| 1 | 2x |
"""


def test_parse_tables_finds_all_tables_and_cells():
    tables = parse_tables(DOC)
    assert len(tables) == 2
    t = tables[0]
    assert t.header == ["policy", "hit % / p99", "note"]
    assert t.column("note") == ["base", "best"]
    assert t.where(policy="LFU").rows == [["**LFU**", "25.5 / 1,423", "best"]]
    assert tables[1].rows == [["1", "2x"]]
    assert t.heading == "Results" and tables[1].heading == "Results"
    assert parse_tables("## 8 req/s\n\n| a |\n|---|\n| 1 |\n")[0].heading == "8 req/s"


def test_number_and_clean():
    assert number("16.2 / 463") == 16.2
    assert number("25.5 / 1,423", 1) == 1423
    assert number("k=4 (2.03x)", 1) == 2.03
    assert number("-3.5 ms") == -3.5
    assert clean(" **best** ") == "best"
    with pytest.raises(ValueError):
        number("n/a")


def test_nice_ticks_cover_range_with_round_steps():
    ticks = nice_ticks(0, 63.7)
    assert ticks[0] == 0 and ticks[-1] >= 63.7
    steps = {round(b - a, 6) for a, b in pairwise(ticks)}
    assert len(steps) == 1 and steps.pop() in (10, 20, 25)


def _parse_svg(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def test_bar_chart_is_valid_svg_with_one_rect_per_bar():
    svg = bar_chart(
        ["a", "b", "c"],
        {"LRU": [1, 2, 3], "LFU <x>": [2, 3, 4]},
        title="Hit rate & more",
        ylabel="%",
    )
    root = _parse_svg(svg)
    ns = "{http://www.w3.org/2000/svg}"
    bars = [r for r in root.iter(ns + "rect") if r.find(ns + "title") is not None]
    assert len(bars) == 6
    # Taller value -> taller bar.
    h = [float(r.get("height")) for r in bars]
    assert h[0] < h[2] < h[4]
    assert "LFU &lt;x&gt;" in svg


def test_log_bar_chart_handles_wide_ranges():
    svg = bar_chart(["x", "y"], {"p99": [96, 101035]}, title="t", ylabel="ms", log=True)
    _parse_svg(svg)
    assert ">100000<" in svg.replace(",", "")


def test_line_chart_has_polyline_per_series():
    svg = line_chart([1, 8, 32], {"a": [2.0, 1.7, 1.2], "b": [2.0, 1.9, 1.8]}, title="t", ylabel="x")
    root = _parse_svg(svg)
    assert len(list(root.iter("{http://www.w3.org/2000/svg}polyline"))) == 2


def test_mismatched_series_rejected():
    with pytest.raises(ValueError):
        bar_chart(["a", "b"], {"s": [1]}, title="t", ylabel="y")
