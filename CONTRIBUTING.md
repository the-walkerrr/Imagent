# Contributing to Imagent

Thank you for helping. Bug reports, fixes and ideas are all welcome.

## Set up

With [uv](https://docs.astral.sh/uv/) (recommended). Install uv first if you do not have it (`uv --version` checks):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                              # macOS / Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
```

Other ways to install uv (Homebrew, pip, WinGet) are in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). Then:

```bash
git clone https://github.com/the-walkerrr/Imagent.git && cd Imagent
uv venv --python 3.11                      # or any Python from 3.11 to 3.14; uv downloads it if missing
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
git config core.hooksPath .githooks        # run the tests before every commit
```

Or with pip:

```bash
git clone https://github.com/the-walkerrr/Imagent.git && cd Imagent
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip        # editable installs need a recent pip
python -m pip install -e ".[dev]"
git config core.hooksPath .githooks        # run the tests before every commit
```

The code needs Python 3.11 or newer (CI tests 3.11 to 3.14), so do not use syntax newer than 3.11 outside `from __future__ import annotations` type hints.

## Run the tests

```bash
python -m unittest
```

The tests use a temporary Imagent folder and never touch `~/.imagent`. `tests/test_ollama_live.py` runs the real Ollama and the real models, and is skipped unless you ask for it (see the top of that file).

The set of test pictures that `imagent setup` downloads is kept in `tests/data/images.zip`. The tests use that copy and never go online. If you change it, update `TEST_PICTURES_SHA256` and `TEST_PICTURES_URL` in `src/imagent/config.py` and attach the new zip to a GitHub release whose tag starts with `v` (for example `v0.1.0`; `TEST_PICTURES_URL` points at `releases/download/<tag>/images.zip`).

## Send a change

1. Open an issue first for anything bigger than a small fix, so we can agree on the approach.
2. Make your change on a branch, with a test for it.
3. Make sure `python -m unittest` passes.
4. Open a pull request that says what changed and why.

## Releasing (maintainers)

1. Change `APP_VERSION` in `src/imagent/config.py`.
2. Merge to `main`, then publish a GitHub release tagged `v<version>`.
3. The `Publish` workflow builds the package and uploads it to PyPI with trusted publishing.

To try a build by hand: `python -m build && twine check dist/*`.

## Project layout

```
src/imagent/
  cli.py  __main__.py   the `imagent` command
  commands/             one module per command (add is in scan.py), plus the menu and the after-add menu
  config.py             every setting
  db/  vlm/  pipeline/  image_processing/  text_processing/  os_specific/  prompts/
tests/
```
