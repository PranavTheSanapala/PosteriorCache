"""Check that a tag may be released, and print its release notes.

    python scripts/release_notes.py v1.0.0

The tag has to be ``v`` plus the package version: the README on PyPI links to files at
that tag, and an installed version cannot be replaced there, so a mismatch would leave
its links broken for good. The changelog has to have a dated section for the version,
which becomes the notes, and nothing may be left under "Unreleased".
"""

from __future__ import annotations

import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def release_notes(tag: str, version: str, changelog: str) -> str:
    """The changelog section of ``version``. Raises ValueError if ``tag`` cannot be released."""
    if tag != f"v{version}":
        raise ValueError(
            f"the tag is {tag}, but the package is {version}: tag it v{version}, "
            "or change __version__ in src/softmaxx/__init__.py first"
        )
    parts = re.split(r"^## (.+)\n", changelog, flags=re.M)
    sections = dict(zip(parts[1::2], (text.strip() for text in parts[2::2]), strict=True))
    if sections.get("Unreleased"):
        raise ValueError(f'CHANGELOG.md still has entries under "Unreleased": move them to {version}')
    for heading, text in sections.items():
        if re.fullmatch(re.escape(version) + r" \(\d{4}-\d\d-\d\d\)", heading):
            if not text:
                raise ValueError(f"the section {heading} of CHANGELOG.md is empty")
            return text
    raise ValueError(f'CHANGELOG.md has no section "## {version} (YYYY-MM-DD)"')


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    version = runpy.run_path(str(ROOT / "setup.py"))["version"]()
    try:
        print(release_notes(sys.argv[1], version, (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")))
    except ValueError as problem:
        sys.exit(f"Not releasing: {problem}")


if __name__ == "__main__":
    main()
