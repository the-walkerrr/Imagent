# Contributing to Imagent

Thank you for helping. Bug reports, fixes and ideas are all welcome.

## Set up

### 1. uv (recommended)

#### Install uv

- macOS, Linux:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

  Windows:

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

Other ways to install uv (Homebrew, pip, WinGet) are in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

#### Get the code

- Open a new terminal, then run:

  ```bash
  git clone https://github.com/the-walkerrr/Imagent.git
  ```

  ```bash
  cd Imagent
  ```

#### Create a virtual environment

- Any Python from 3.11 to 3.14 works (uv downloads it if missing):

  ```bash
  uv venv --python 3.11
  ```

#### Activate it

- macOS, Linux:

  ```bash
  source .venv/bin/activate
  ```

  Windows:

  ```powershell
  .venv\Scripts\activate
  ```

#### Install Imagent in editable mode

- All systems:

  ```bash
  uv pip install -e ".[dev]"
  ```

### 2. pip

Supported Python versions: 3.11, 3.12, 3.13, 3.14. The example uses 3.13.

#### Check Python

- macOS, Linux:

  ```bash
  python3.13 --version
  ```

  Windows:

  ```powershell
  py -3.13 --version
  ```

If it is not found, see [Install Python 3.13](INSTALL.md#install-python-313-if-not-found).

#### Get the code

- All systems:

  ```bash
  git clone https://github.com/the-walkerrr/Imagent.git
  ```

  ```bash
  cd Imagent
  ```

#### Create a virtual environment

- macOS, Linux:

  ```bash
  python3.13 -m venv .venv
  ```

  Windows:

  ```powershell
  py -3.13 -m venv .venv
  ```

> [!NOTE]
> If this fails on Debian or Ubuntu because `ensurepip` is not available, run `sudo apt install python3.13-venv` and try again.

#### Activate it

- macOS, Linux:

  ```bash
  source .venv/bin/activate
  ```

  Windows:

  ```powershell
  .venv\Scripts\activate
  ```

#### Upgrade pip (editable installs need a recent one)

- All systems:

  ```bash
  python -m pip install --upgrade pip
  ```

#### Install Imagent in editable mode

- All systems:

  ```bash
  python -m pip install -e ".[dev]"
  ```

### After installing

Turn on the Git hook that runs the tests before every commit:

```bash
git config core.hooksPath .githooks
```

### Run Imagent

With the virtual environment active:

```bash
imagent
```

Your code changes take effect the next time you run it, with no reinstall. All commands are in the [README](README.md).

> [!WARNING]
> A development copy uses the same `~/.imagent` folder as a normal install. If you already use Imagent, you are working on your real index.

### Python version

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
