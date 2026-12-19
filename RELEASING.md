# Releasing Disimpy

The version in `pyproject.toml` is the only source of the version. A full
release has a version `X.Y.Z` or `X.Y.Z.postN`. A pre-release has another
version, for example `0.4.0rc1`. The release tag is `v` and the version, for
example `v0.4.0`.

## Each release

1. Run all tests on a physical NVIDIA GPU.
2. In a pull request, set the version in `pyproject.toml` and update
   `docs/source/release_notes.rst`. Make sure that the Read the Docs build of
   the pull request passes.
3. For a full release, merge the pull request into `main` and wait for CI to
   pass on `main`. For a pre-release, the pull request can go into another
   branch.
4. On GitHub, draft a new release. Make a new tag `v<version>` on the commit
   from step 3. Write concise release notes. Select "Set as a pre-release" for
   a pre-release only. Publish the release.
5. The `release.yml` workflow does these steps:
   - It makes sure that the tag is `v` and the version, and that the
     pre-release flag agrees with the version.
   - For a full release, it makes sure that the commit is on `main` and that
     CI passed on `main` for this commit.
   - It builds the sdist and the wheel and publishes them to TestPyPI.
   - For a full release, it publishes them to PyPI.
   - It attaches the sdist and the wheel to the GitHub release.
6. Install the release in a clean environment and import it. For a
   pre-release, download disimpy from TestPyPI without its dependencies, and
   then install the dependencies from PyPI:

   ```
   pip download --no-deps --index-url https://test.pypi.org/simple/ --dest testpypi "disimpy==<version>"
   pip install "./testpypi/disimpy-<version>-py3-none-any.whl[cu13]"
   ```

7. For a full release, make sure that the `stable` documentation on Read the
   Docs shows the new version.

If only the `assets` job fails, fix the problem and select "Re-run failed
jobs". Do not select "Re-run all jobs": the `pypi` job and the upload of the
assets fail for files that are already there.

If another job fails, delete the release and its tag, fix the problem, and
start again from step 2. PyPI and TestPyPI do not accept the same file twice,
even after you delete it. The `testpypi` job skips the files that are already
on TestPyPI, so TestPyPI keeps the old files. If the version is on PyPI, or
if the files change after the version is on TestPyPI, use a new version.

## Merge a release branch

The repository allows only squash merges. To keep the commits of a release
branch, for example `release/v0.4.0`, when you merge it into `main`:

1. In the repository settings, allow merge commits.
2. Merge the pull request into `main` with a merge commit.
3. In the repository settings, allow only squash merges again.

GitHub deletes the release branch after the merge.

## Setup

These settings are necessary for the workflow:

- GitHub environments `testpypi` and `pypi`. Only `v*` tags can deploy to
  them.
- A trusted publisher on TestPyPI and on PyPI for the repository
  `kerkelae/disimpy`, the workflow `release.yml`, and the environment
  `testpypi` or `pypi`.
