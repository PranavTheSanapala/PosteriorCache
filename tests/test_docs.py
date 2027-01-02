"""Keep the documents honest: links that lead somewhere, results that say what they are."""

import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results"
PAGES = sorted([
    *ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "verified").glob("*.md")
])
KINDS = ["Real model", "Production trace", "Stand-in model", "Simulated"]


def prose(page: Path) -> str:
    return re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)


def anchors(page: Path) -> set[str]:
    """The ids GitHub gives a page's headings."""
    found: dict[str, int] = {}
    ids = set()
    for title in re.findall(r"^#+ +(.+?) *$", prose(page), re.M):
        title = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        n = found.get(slug, 0)
        found[slug] = n + 1
        ids.add(f"{slug}-{n}" if n else slug)
    return ids


def sections(page: Path) -> dict[str, str]:
    parts = re.split(r"^## +(.+)$", prose(page), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", prose(page)):
        if re.match(r"[a-z]+:", link):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            broken.append(link)
        elif anchor and target.suffix == ".md" and anchor not in anchors(target):
            broken.append(link)
    assert broken == []


def test_every_result_is_listed_once_under_its_kind():
    listed = sections(RESULTS / "README.md")
    assert list(listed) == KINDS
    rows = [
        name
        for text in listed.values()
        for name in re.findall(r"^\| \[[^]]+\]\(([\w-]+\.md)\) \|", text, re.M)
    ]
    assert sorted(rows) == sorted(p.name for p in RESULTS.glob("*.md") if p.name != "README.md")


def test_the_first_table_of_the_readme_is_all_real_models():
    """It is headed "Measured on real models": nothing else may slip into it."""
    first_screen = (ROOT / "README.md").read_text(encoding="utf-8").split("\n## ")[0]
    cited = set(re.findall(r"^\| \[[^]]+\]\(docs/results/([\w-]+\.md)\)", first_screen, re.M))
    real = sections(RESULTS / "README.md")["Real model"]
    assert cited and cited <= set(re.findall(r"^\| \[[^]]+\]\(([\w-]+\.md)\)", real, re.M))


def test_the_readme_on_pypi_links_to_files_that_exist():
    """PyPI has no files next to the README, so every link there has to be absolute."""
    setup = runpy.run_path(str(ROOT / "setup.py"))
    in_repo = f"{setup['REPO']}/blob/v{setup['version']()}/"
    links = re.findall(r"\]\(([^)\s]+)\)", setup["packaged_readme"]())
    assert [link for link in links if not link.startswith("https://")] == []
    files = [link.removeprefix(in_repo).partition("#")[0] for link in links if link.startswith(in_repo)]
    assert "docs/gateway.md" in files
    assert [name for name in files if not (ROOT / name).exists()] == []
