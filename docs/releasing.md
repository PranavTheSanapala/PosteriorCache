# Cutting a release

1. In `CHANGELOG.md`, rename "Unreleased" to the version and date, `## 1.0.0 (2027-01-11)`.
   Set `__version__` in `src/softmaxx/__init__.py` to the same version.
2. Check it before tagging: `python scripts/release_notes.py v1.0.0` prints the release
   notes, or says what is wrong.
3. Merge to `main`, then tag that commit: `git tag v1.0.0 && git push origin v1.0.0`.

The [release workflow](../.github/workflows/release.yml) stops if the tag is not `v` plus
the package version, or if the changelog is not ready. Otherwise it runs the tests, builds
the package and the container image, and tries both the way a user would. The run then
offers three downloads: `package`, `image` and `release-notes`.

**It publishes nothing.** Uploading to PyPI, pushing the image to a registry and creating
the GitHub release are left to the owner, because a version on PyPI can never be replaced.
