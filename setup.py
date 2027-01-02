"""Everything about the package is in pyproject.toml, except its description on PyPI.

PyPI shows the README, but not the files next to it, so a link to ``docs/gateway.md``
leads nowhere there. The packaged copy links to the same files on GitHub instead, at the
tag of the version it describes.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/PranavTheSanapala/softmaxx"


def version() -> str:
    source = (ROOT / "src" / "softmaxx" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "([^"]+)"', source, re.M).group(1)


def packaged_readme() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # A link with a scheme, or to a heading of the README itself, works as it is.
    return re.sub(r"\]\((?![a-z]+:|#)", f"]({REPO}/blob/v{version()}/", readme)


if __name__ == "__main__":
    from setuptools import setup  # here, because the tests read this file without it

    setup(long_description=packaged_readme(), long_description_content_type="text/markdown")
