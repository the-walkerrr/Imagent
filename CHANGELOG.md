# Changelog

All notable changes to Imagent are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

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
