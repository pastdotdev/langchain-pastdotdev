# Publishing langchain-pastdotdev

Two people do this, in this order:

- **The PyPI owner**: the owner of the `pastdotdev` account on PyPI and of
  the `pastdotdev` organization on GitHub. Steps A and B.
- **The listing owner**: the person who asks LangChain to list past dev in its
  docs, from their own GitHub account. Step C.

Step C starts only when step B is complete, because LangChain's listing links
to the package on PyPI.

## Before you start

Run the tests with a real project key one time. The live test spends a few
credits (one small Ingest and one Recall).

```bash
cd langchain-pastdotdev
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
PAST_API_KEY="past_sk_..." pytest
```

All tests must pass and none may be skipped.

## A. The PyPI pending publisher (PyPI owner)

The release uses PyPI Trusted Publishing: PyPI accepts an upload from one
GitHub workflow, so no API token is made, stored or typed. Do this step
first. A pending publisher is allowed before the project exists on PyPI.

1. Sign in to PyPI as the `pastdotdev` account and open
   https://pypi.org/manage/account/publishing/.
2. Under "Add a new pending publisher", choose **GitHub** and fill in:

| Field | Value |
| :- | :- |
| PyPI Project Name | `langchain-pastdotdev` |
| Owner | `pastdotdev` |
| Repository name | `langchain-pastdotdev` |
| Workflow name | `publish.yml` |
| Environment name | (empty) |

3. Click **Add**.

## B. The repository and the release (PyPI owner)

The PyPI page and the LangChain listing link to
`https://github.com/pastdotdev/langchain-pastdotdev`.

1. Create the public repository `pastdotdev/langchain-pastdotdev`, with no
   README, license or `.gitignore` (the folder has them).
2. Copy this folder as it is into the repository, with its `.github` folder,
   then commit and push:

```bash
git init -b main
git add .
git commit -m "langchain-pastdotdev 0.1.0"
git remote add origin git@github.com:pastdotdev/langchain-pastdotdev.git
git push -u origin main
```

3. Push the version tag. The tag must be `v` followed by `__version__` in
   `src/langchain_pastdotdev/_version.py`:

```bash
git tag v0.1.0
git push origin v0.1.0
```

4. The tag starts `.github/workflows/publish.yml`. It checks that the tag
   matches the version, runs the tests, builds the sdist and the wheel, runs
   `twine check`, and uploads them to PyPI. Watch it under the repository's
   **Actions** tab. On the first upload, PyPI makes the project and the
   pending publisher becomes an ordinary trusted publisher.
5. Check the release from a clean environment:

```bash
python -m venv /tmp/check && /tmp/check/bin/pip install langchain-pastdotdev
/tmp/check/bin/python -c "import langchain_pastdotdev as p; print(p.__version__)"
```

For a later release, change `__version__` in
`src/langchain_pastdotdev/_version.py`, commit, push, and push the new tag
(for example `v0.1.1`).

### Fallback: upload with an API token

Use this only if Trusted Publishing cannot be used.

1. Make an API token on PyPI for the `pastdotdev` account
   (https://pypi.org/manage/account/token/). For the first upload the scope
   must be "Entire account", because the project does not exist yet. After
   the first upload, replace it with a token scoped to `langchain-pastdotdev`.
2. Build and upload from a clean checkout of the tag. When twine asks, the
   user name is `__token__` and the password is the token.

```bash
python -m pip install --upgrade build twine
rm -rf dist
python -m build
twine check dist/*
twine upload dist/*
```

## C. The LangChain docs listing (listing owner)

LangChain takes no integration code and no hand-made docs pull request. A
package under 50,000 monthly downloads is listed through an issue: a
maintainer labels it, and a bot opens the pull request that adds a row to
`scripts/data/integration_external_docs.yaml`. A hand-made listing pull
request is closed automatically. All the text is in [LISTING.md](LISTING.md).

1. Open https://github.com/langchain-ai/docs/issues/new?template=06-integration-submission.yml
   and fill in the fields of LISTING.md, issue 1 (the middleware).
2. When it is listed, open issue 2 (the retriever) and issue 3 (the tools)
   the same way. One issue names one component type.
3. Answer the maintainers on the issue. Do not open a pull request.
