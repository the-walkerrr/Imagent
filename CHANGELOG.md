# Changelog

All notable changes to Imagent are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1]

- A picture that was set aside because Imagent could not read it is indexed again by the next scan once it can be read, even when nothing else is waiting. The scan no longer lists it as failed.
- `imagent uninstall` counts the space of the locked model copies once, so "Storage used" is no longer about double the real size.
- Setup deletes the test pictures (about 200 MB unpacked) from the data folder once its check is done.
- Free disk space is shown in the same unit everywhere (decimal GB, as macOS shows it).
- A scan says so when a folder holds no pictures.
- The README explains what installing on a Python older than 3.11 looks like.
- Running a command before setup, or after uninstall, no longer creates the `~/.imagent` folder and an empty database.

## [0.1.0]

First beta release.

- Index folders of pictures and search them by describing what is in them, all on your own computer.
- Formats: JPG, PNG, WebP, HEIC/HEIF, BMP, TIFF, GIF and AVIF.
- A vision model describes each picture and a text-reading step (OCR) reads the words in it; both feed one search index.
- `imagent setup` installs a private copy of Ollama when the computer has none, locks the three models, and measures the computer.
- `imagent setup` also downloads a set of 30 CC0 test pictures once (23 MB, checked against a pinned SHA-256) to check that the computer can read them. They are not part of the installed package.
- Pictures are recognised by their pixels, so copies, renames and moves are not analysed twice.
- Commands: `setup`, `add`, `scan`, `search`, `delete`, `failed`, `forget`, `settings`, `uninstall` and `help`, plus a menu.
- macOS, Linux and Windows.
