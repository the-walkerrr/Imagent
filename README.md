# Imagent (Beta)

**Local image indexing and search tool.**

- **Private:** everything runs on your computer, and your images never leave it.
- **Offline:** after setup, no internet connection is needed.
- **Cross-platform:** macOS, Linux and Windows.
- **Wide format support:** JPG, PNG, WebP, HEIC/HEIF, BMP, TIFF, GIF and AVIF.

## Requirements

Python 3.11 or newer (tested on 3.11 to 3.14); check with `python3 --version` (Windows: `py --version`). The Python that comes with macOS and some Linux systems is older. On an older Python, `pip install imagent-cli` stops with `No matching distribution found for imagent-cli`, or says the package needs a different Python version; install a newer Python from [python.org](https://www.python.org/downloads/) (or Homebrew: `brew install python@3.13`) and use it, for example `python3.13 -m pip install imagent-cli`. You do not need to install [Ollama](https://ollama.com) yourself: setup installs its own copy for Imagent when the computer has none (see below).

## Install

```bash
pip install imagent-cli
```

This adds the `imagent` command to your computer. If `pip` is not found, use `python3 -m pip install imagent-cli` (Windows: `py -m pip install imagent-cli`).

If pip stops with `externally-managed-environment` (common with Homebrew Python on macOS and with recent Linux distributions, which do not allow installs into the system Python), install it with [pipx](https://pipx.pypa.io) instead, which gives `imagent` its own hidden environment and still makes the command available everywhere:

```bash
pipx install imagent-cli
```

### If pip is not installed

Check with `python3 -m pip --version` (Windows: `py -m pip --version`). If it says `No module named pip`, install it for your system:

**macOS.** Python from [python.org](https://www.python.org/downloads/) or Homebrew already includes pip. With Homebrew (install it from [brew.sh](https://brew.sh) first if `brew` is not found):

```bash
brew install python@3.13
python3.13 -m pip --version
```

**Windows.** The installer from [python.org](https://www.python.org/downloads/windows/) includes pip. On its first screen, tick **Add python.exe to PATH**. Or from a terminal:

```powershell
winget install Python.Python.3.13
```

Open a new terminal afterwards, then check with `py -m pip --version`. If Python is already installed but pip is missing, run `py -m ensurepip --upgrade`.

**Linux.** Install pip with your package manager:

```bash
sudo apt install python3-pip      # Debian, Ubuntu, Linux Mint
sudo dnf install python3-pip      # Fedora, RHEL, CentOS
sudo pacman -S python-pip         # Arch, Manjaro
sudo zypper install python3-pip   # openSUSE
```

On Debian and Ubuntu you may also want `sudo apt install pipx` (then run `pipx ensurepath` and open a new terminal), since pip refuses to install into the system Python there (see `externally-managed-environment` above).

On any system where Python is installed but pip is missing, `python3 -m ensurepip --upgrade` also works (Debian and Ubuntu disable it; use `apt` there).

To work on Imagent itself, see [CONTRIBUTING.md](CONTRIBUTING.md).

Then set it up (once). It checks Ollama (and installs it if needed), downloads the three models, locks them, downloads a small set of test pictures (23 MB, once, deleted again after the check) to check that your computer can read them, measures your computer and asks how many deleted pictures to remember (see below):

```bash
imagent setup
```

## Use

```bash
imagent search "red car at night"   # show the pictures that best match a description
imagent search                      # keep searching until you type exit
imagent search --full "red car"     # show each result's full description instead of its one-line summary (--short for the summary)
imagent add ~/Pictures         # add a folder, then choose what to do next: scan and index it, add another, delete folders, search
imagent add                    # the same, picking the folder from suggestions as you type
imagent scan                        # scan every folder you added, then index what is pending (asks for a folder if none is added yet)
imagent delete ~/Pictures           # remove a folder from the scan list and what was indexed from it (several folders can be given; quote a path with spaces)
imagent delete                      # the same, ticking the folders to remove from the scan list
imagent failed                      # list the pictures that could not be indexed, and why
imagent forget                      # delete what Imagent remembers about deleted pictures (two confirmations)
imagent settings                    # change the settings below from a menu, or uninstall
imagent help                        # explain each command briefly
imagent                             # open a menu (arrow keys and Enter) with the common choices
```

`imagent --help` lists the commands. To index: run `imagent add` with a folder, or without one to pick it from a list, then choose "Scan and index this folder" (the menu comes back after each choice, so you can add more folders), then `imagent search`. Run `imagent scan` later to bring all of them up to date.

## Settings

`imagent settings` (also in the menu) changes these, each picked from a list; they are kept in the index database:

- **Deleted pictures Imagent remembers:** none, 100, 500 (the default), 1000, 2000 or 5000. Choosing fewer than are remembered now forgets the oldest ones, after asking.
- **Search results show:** the one-line summary (the default) or the whole description. `imagent search --full` and `--short` change it for one search.

The models and what setup measured about your computer are not settings: they are locked at setup (see below). Uninstall is in the settings menu too.

## Pictures that come back

A picture is recognised by its pixels, whatever its name, folder or embedded details (EXIF) are. The vision model looks at each picture once:

- **Copies and renames:** a new file with the same pixels as a picture already indexed gets that picture's description and search data again, so it is not analysed a second time. A renamed or moved file keeps its index, also when it was moved into another folder you added, whichever of the two folders is scanned first.
- **Deleted pictures:** when a scan finds that a picture was deleted, Imagent can remember what it learned about it (its description and search data; not the picture, and not where it was). If the same picture comes back later (restored from a backup, copied, or moved into a folder you add later), it is not analysed again. Search never shows remembered pictures.

Setup asks how many deleted pictures to remember: pick one from the list (none, 100, 500, 1000, 2000 or 5000). When there are more than that, the oldest are forgotten first. Until you have answered, nothing is remembered. To delete what is remembered now, run `imagent forget` (or choose it in the menu); your indexed pictures and your choice are not touched.

When copies of one picture are indexed (in one folder or several), a search shows them as one result and lists where the other copies are, so its results are different pictures. Deleting a folder does not keep the analysis of a picture whose copy is still indexed in another folder: it is still in use.

A picture with transparent parts is shown to the model, and to the text reader, on a white background, as an image viewer shows it. A picture Imagent is not allowed to read (its permissions) is set aside with a message saying so, and tried again on every scan, so allowing it to be read is enough. The scan summary counts pictures that could not be indexed on a line of their own ("Failed"), not as waiting to be indexed.

A description is only used again when it was made with the same models, prompt and text-reading engine as a new one would be; otherwise the picture is analysed again.

## When a model does not fit your computer

Setup tries each model for real. If one cannot run here, or cannot write a description in the form Imagent needs, setup says which one, removes what it downloaded for it (a model that was already on your computer is never removed) and asks again; the prompt you copy for an AI chat then lists the models that already failed.

If a picture cannot be indexed because Ollama ran out of memory, stopped or did not reply in time, `imagent scan` lists those pictures and why, and asks whether to try them again with lower settings (a longer wait, the model paged in from disk, a smaller picture). The lower settings apply only to those pictures, each by what went wrong with it; your usual settings do not change. The default answer is no.

## The models are locked

`imagent setup` saves a private copy of each of the three models (vision, text and embedding), so a later `ollama pull` cannot change them. Different embedding models give different vectors for the same text, so changing a model would break every search of what is already indexed. To use other models, uninstall Imagent and set it up again (this clears the index).

## Where your data lives

Everything is in `~/.imagent` (on Windows, `.imagent` in your user folder), on every OS.

Holds `imagent.db` (the index), `config.json`, `install_record.json` (what setup added, so uninstall removes only that) and `last_error.log`.

## Ollama

If `imagent setup` finds no Ollama, or one that is too old, it downloads Ollama's official build for your computer into a folder of its own next to the data folder, with no administrator rights, no package manager and no change to `PATH`. The download is large, so make sure there is enough free disk space. Every file is checked against Ollama's published checksums, and those are checked against a checksum built into Imagent. This copy is used only by Imagent, and it keeps its models there too. An Ollama you already have, if it is recent enough, is used as it is and nothing is installed.

Imagent's own Ollama is in `~/.imagent-tools/ollama` (on Windows, `.imagent-tools\ollama` in your user folder), on every OS.

The copy has no GPU drivers, so an NVIDIA GPU is used only if its driver is already installed. For an AMD GPU (Linux or Windows) or an NVIDIA Jetson board, setup also downloads the extra files Ollama publishes for it. A computer with an NVIDIA GPU gets no extra files, even when it has an AMD one too, and neither does a Mac.

## Uninstall

```bash
imagent uninstall      # (or Uninstall in `imagent settings`) deletes the index, the data folder and the models Imagent downloaded (three confirmations), then asks whether to remove Imagent's own Ollama too
pip uninstall imagent-cli  # removes the program itself
```

Your pictures, an Ollama you installed yourself and any model you had before Imagent are never touched. Imagent's own Ollama is removed only if you answer yes (the default is to keep it); you can delete its folder yourself at any time.

## Troubleshooting

| Message | What to do |
| --- | --- |
| `Imagent is not set up yet` | Run `imagent setup`. |
| `No indexed images found` | Run `imagent add` with a folder first. |
| `The ... model ... is not the same version` | The models are locked. Put the original version back (`imagent setup` restores it when it can), or uninstall and set up again, which clears the index. |
| `...is on a network drive` / `...external or removable drive` | Copy the pictures to your computer's own disk. |

## Contributing

Bug reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, run the tests and send a change. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Imagent is released under the [MIT License](LICENSE). The test pictures that setup downloads are public-domain or CC0 photographs from Wikimedia Commons; their sources and authors are in the `manifest.json` inside the download.
