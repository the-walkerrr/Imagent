#!/usr/bin/env python3
"""
imagent/commands/menu.py — Imagent: the menu that ``imagent`` opens when it is run with no command. Pick an entry with the arrow keys and Enter.

It only opens once setup is complete: when it is not, ``cli.py`` runs setup first (``needs_setup``), then opens the menu.
It runs the chosen command and ends with that command's exit code; "Exit" just closes the menu. "Show the images that could not be indexed" is only
offered when there are some (images are retried by themselves; this only tells the user which ones could not be indexed and why).
"Manage folders" (always offered) opens a second menu, which lists the added folders at the top (with how many of their pictures are indexed),
with "Add a folder", "Delete a folder" (only once a folder has been added) and "Back". "Scan folders and index images" is only offered once a
folder has been added (until then there is nothing to scan). "Search your images" is only
offered once some image is indexed (until then there is nothing to search). "Help" (``imagent help``) and "Settings" (``imagent settings``, which also holds Uninstall) are always offered, just before "Exit", Settings last.
(Forgetting the deleted pictures Imagent remembers is in Settings, not here.)

The IMAGENT banner (``show_header``) is printed by ``cli.py`` once, before the command or the menu runs; ``main`` here does not print it, so a menu that opens
at the end of a scan or of setup does not repeat it.

It also opens at the end of ``imagent search`` (when the user types exit, or after a single query), and of ``imagent scan``, and of a scan started from the menu that follows ``imagent add``, once the pictures are indexed (``open_after_indexing``; terminal only).

"""

from __future__ import annotations

import os
import subprocess
import sys

import questionary

from imagent import config
from imagent.db.connection import init_db
from imagent.db.operations import count_embeddings, get_device_settings, get_exhausted_backlog, get_model_settings, list_roots, root_stats
from imagent.pipeline import console
from imagent.pipeline.console import make_output_safe

EXIT = "exit"
FROM_MENU_ENV = "IMAGENT_FROM_MENU"  # set for a command the menu starts (a separate program): the banner is on the screen already, so it does not print it again

SEARCH = ("Search your images", "search")
ADD_FOLDER = ("Add a folder", "add")
SCAN = ("Scan folders and index images", "scan")
DELETE_FOLDER = ("Delete a folder", "delete")
MANAGE_FOLDERS = ("Manage folders", "folders")  # not a command: it opens the folders menu
BACK = "back"
BACK_EXIT_CODE = 3  # what a command the menu started ends with when Back was picked in it: show the main menu again
FAILED_COMMAND = "failed"
SETTINGS = ("Settings", "settings")
HELP = ("Help: what each command does", "help")

STYLE = questionary.Style([
    ("qmark", "fg:ansidefault bold"),
    ("question", "fg:ansidefault bold"),
    ("pointer", "fg:ansidefault bold"),
    ("highlighted", "fg:ansidefault bold underline"),
    ("answer", "fg:ansidefault bold"),
    ("instruction", "fg:ansibrightblack"),
])


LOGO = """\
█████  █   █   ███    ████  █████  █   █  █████
  █    ██ ██  █   █  █      █      ██  █    █
  █    █ █ █  █████  █  ██  ████   █ █ █    █
  █    █   █  █   █  █   █  █      █  ██    █
█████  █   █  █   █   ████  █████  █   █    █"""
TAGLINE = "Local image indexing and search tool."


def show_header() -> None:
    """The name in big letters with the one-line description under it, after a blank line so it never touches the command typed above.

    Called once, by ``cli.py``, at the start of every run. Nothing in a command the menu started (the banner is on the screen above)."""
    if os.environ.get(FROM_MENU_ENV):
        return
    questionary.print("")
    questionary.print(LOGO, style="bold")
    questionary.print("")
    questionary.print(TAGLINE)
    questionary.print("")


def failed_count() -> int:
    """How many images could not be indexed after every try; 0 if that cannot be found out (the menu must always appear)."""
    try:
        conn = init_db(str(config.DB_PATH))
        try:
            return len(get_exhausted_backlog(conn, config.BACKLOG_MAX_ATTEMPTS))
        finally:
            conn.close()
    except Exception:
        return 0


def added_folders() -> list[str] | None:
    """A line for each folder that was added, with how many of its pictures are indexed, the most recently scanned first; None if that
    cannot be found out (the menu must always appear)."""
    try:
        conn = init_db(str(config.DB_PATH))
        try:
            return [f"{root['path']}   ({_progress(conn, root)})" for root in list_roots(conn)]
        finally:
            conn.close()
    except Exception:
        return None


def _progress(conn, root: dict) -> str:
    """How much of an added folder is indexed; how many pictures it holds is only known once it has been scanned."""
    if root["last_scanned_at"] is None:
        return "not scanned yet"
    stats = root_stats(conn, root["root_id"])
    return f"{stats['images']:,}/{stats['total']:,} indexed"


def has_folders() -> bool:
    """True when at least one folder has been added; True if that cannot be found out (the menu must always appear, complete)."""
    try:
        conn = init_db(str(config.DB_PATH))
        try:
            return bool(list_roots(conn))
        finally:
            conn.close()
    except Exception:
        return True


def has_indexed_images() -> bool:
    """True when at least one image is indexed (searchable, as search itself counts them); True if that cannot be found out (the menu must always appear, complete)."""
    try:
        conn = init_db(str(config.DB_PATH))
        try:
            return count_embeddings(conn) > 0
        finally:
            conn.close()
    except Exception:
        return True


def needs_setup() -> bool:
    """True when setup has not been completed: the models are not locked or this computer has not been measured.

    With no database at all (never set up, or uninstalled) it is True without opening anything: opening the database would create it, and
    the data folder with it, so a command run after uninstall would leave Imagent's folder behind again.

    False if that cannot be found out, so the menu still appears (it offers Settings, which holds Uninstall, which a damaged database may need).
    """
    try:
        if not config.DB_PATH.exists():
            return True
        conn = init_db(str(config.DB_PATH))
        try:
            return get_model_settings(conn) is None or get_device_settings(conn) is None
        finally:
            conn.close()
    except Exception:
        return False


def choices(failed: int = 0, folders: bool = True, indexed: bool = True) -> list:
    shown = [(f"Show the {failed} image(s) that could not be indexed", FAILED_COMMAND)] if failed else []
    entries = ([*([SEARCH] if indexed else []), SCAN, MANAGE_FOLDERS] if folders else [MANAGE_FOLDERS]) + shown + [HELP, SETTINGS, ("Exit", EXIT)]
    return [questionary.Choice(title, value=command) for title, command in entries]


def folder_choices(added: list[str] | None) -> list:
    """The folders menu: the folders that were added (only shown: the arrow keys skip them), then add a folder, delete one (only once a
    folder has been added) and go back. ``added`` is what ``added_folders`` returned: with None, nothing is listed but deleting is offered."""
    entries = [ADD_FOLDER, *([DELETE_FOLDER] if added != [] else []), ("Back", BACK)]
    listed = [questionary.Separator(line) for line in ("Added folders:", *(f"  {folder}" for folder in added), " ")] if added else []
    return listed + [questionary.Choice(title, value=command) for title, command in entries]


def ask(question: str, entries: list):
    """The value of the entry picked; Ctrl+C ends the program."""
    # The blank separator is skipped by the arrow keys; it only leaves a gap between the question and the entries.
    choice = questionary.select(question, choices=[questionary.Separator(" ")] + entries, qmark="▌", pointer="»", instruction=" ", style=STYLE).ask()
    if choice is None:  # Ctrl+C; questionary already said so
        sys.exit(1)
    return choice


def open_after_indexing() -> None:
    """Open the main menu once pictures are indexed or a search has ended, so the user can go on from there. Only with a terminal to answer in: a script just ends."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        questionary.print("")  # the banner is not printed again here, so this blank line keeps the menu from touching what the scan printed
        main()


def main() -> None:
    make_output_safe()
    while True:
        while True:
            choice = ask("What would you like to do?", choices(failed_count(), has_folders(), has_indexed_images()))
            if choice != MANAGE_FOLDERS[1]:
                break
            questionary.print("")  # keeps the folders menu from touching the main-menu answer line left on the screen
            choice = ask("Manage folders", folder_choices(added_folders()))
            if choice != BACK:
                break
            questionary.print("")  # and this keeps the main menu from touching the "Manage folders Back" line
        if choice == EXIT:
            return
        command = choice.split()
        process = subprocess.Popen([sys.executable, "-m", "imagent", *command], env={**os.environ, FROM_MENU_ENV: "1"})
        while True:
            try:
                code = process.wait()
                break
            except KeyboardInterrupt:
                continue  # the command got the same Ctrl+C and is ending by itself: wait for it, do not cut it short
        if code != BACK_EXIT_CODE:
            break
    console.gap_shown = True  # the command left the blank line when it ended
    sys.exit(code)
