"""A tag that does not match the package or the changelog must stop the release."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
release_notes = runpy.run_path(str(ROOT / "scripts" / "release_notes.py"))["release_notes"]

CHANGELOG = """# Changelog

## Unreleased

## 1.2.0 (2027-01-10)

- New: a thing.
  ### not a heading

## 1.1.0 (2027-01-02)

- Fixed: another.
"""


def test_the_notes_are_the_section_of_that_version_only():
    notes = release_notes("v1.2.0", "1.2.0", CHANGELOG)
    assert notes.startswith("- New: a thing.") and "another" not in notes


@pytest.mark.parametrize("tag", ["1.2.0", "v1.2", "v1.2.0rc1", "v1.1.0"])
def test_a_tag_that_is_not_the_version_is_refused(tag):
    with pytest.raises(ValueError, match="tag it v1.2.0"):
        release_notes(tag, "1.2.0", CHANGELOG)


def test_entries_left_under_unreleased_are_refused():
    changelog = CHANGELOG.replace("## Unreleased\n", "## Unreleased\n\n- New: forgotten.\n")
    with pytest.raises(ValueError, match="Unreleased"):
        release_notes("v1.2.0", "1.2.0", changelog)


def test_a_version_without_a_dated_section_is_refused():
    with pytest.raises(ValueError, match="no section"):
        release_notes("v1.3.0", "1.3.0", CHANGELOG)
    # The dots are dots: 1.1.0 must not be found for 1.1x0, nor 1.2.0 for 1.2.0rc1.
    with pytest.raises(ValueError, match="no section"):
        release_notes("v1.2.0rc1", "1.2.0rc1", CHANGELOG)


def test_the_real_changelog_has_the_section_of_the_last_release():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    released = changelog.replace(changelog.split("## Unreleased")[1].split("\n## ")[0], "\n")
    assert release_notes("v1.0.0rc1", "1.0.0rc1", released)
