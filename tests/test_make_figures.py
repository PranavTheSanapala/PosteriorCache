import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "benchmarks" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_figure_builds_from_committed_results(tmp_path):
    mod = _load()
    written = mod.build(ROOT / "docs" / "results", tmp_path)
    assert {p.name for p in written} == set(mod.FIGURES)
    for p in written:
        ET.fromstring(p.read_text())  # well-formed SVG


def test_committed_figures_are_up_to_date(tmp_path):
    mod = _load()
    for p in mod.build(ROOT / "docs" / "results", tmp_path):
        committed = ROOT / "docs" / "figures" / p.name
        assert committed.read_text() == p.read_text(), (
            f"{committed} is stale: run python benchmarks/make_figures.py"
        )
