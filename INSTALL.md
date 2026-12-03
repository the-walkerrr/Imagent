# Installing Imagent

## 1. uv (recommended)

### Install uv

- macOS, Linux:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

  Windows:

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

### Install Imagent

- Open a new terminal, then run (uv downloads a supported Python if needed):

  ```bash
  uv tool install imagent-cli
  ```

> [!NOTE]
> If `imagent` is not found, run `uv tool update-shell` and open a new terminal.

## 2. pip

Supported Python versions: 3.11, 3.12, 3.13, 3.14. The example uses 3.13.

### Check Python

- macOS, Linux:

  ```bash
  python3.13 --version
  ```

  Windows:

  ```powershell
  py -3.13 --version
  ```

### Install Python 3.13 (if not found)

- macOS:

  ```bash
  brew install python@3.13
  ```

  Windows (or use the installer from [python.org](https://www.python.org/downloads/windows/) and tick **Add python.exe to PATH**):

  ```powershell
  winget install Python.Python.3.13
  ```

  Debian, Ubuntu:

  ```bash
  sudo apt install python3.13
  ```

  Fedora:

  ```bash
  sudo dnf install python3.13
  ```

### Check pip

- macOS, Linux:

  ```bash
  python3.13 -m pip --version
  ```

  Windows:

  ```powershell
  py -3.13 -m pip --version
  ```

### Install pip (if it says `No module named pip`)

- macOS, Linux:

  ```bash
  python3.13 -m ensurepip --upgrade
  ```

  Debian, Ubuntu:

  ```bash
  sudo apt install python3-pip
  ```

  Windows:

  ```powershell
  py -3.13 -m ensurepip --upgrade
  ```

### Install Imagent

- macOS, Linux:

  ```bash
  python3.13 -m pip install imagent-cli
  ```

  Windows:

  ```powershell
  py -3.13 -m pip install imagent-cli
  ```

> [!NOTE]
> If pip stops with `error: externally-managed-environment` (Homebrew Python, recent Linux distributions), install with [uv](#1-uv-recommended) instead.

## After installing

```bash
imagent setup
```
