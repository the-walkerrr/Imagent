"""imagent/cli.py — The ``imagent`` command: read the command line and run the command it names.

``imagent`` with no command opens the menu. The menu, like every command except ``setup``, ``uninstall``, ``help`` and ``scheduled-run``, runs setup first if it has not been done, so it only opens once Imagent is set up. Each command is a module in ``imagent/commands``; it is imported only when it is
run, so ``imagent --help`` and a mistyped command answer at once, without loading the image and model libraries.
"""

from __future__ import annotations

import argparse
import os
import sys

from imagent import config
from imagent.pipeline.console import leave_a_gap, make_output_safe, run_cli


SCHEDULED_RUN = "scheduled-run"
HIDDEN_COMMANDS = {SCHEDULED_RUN}  # started by the computer's scheduler, not typed by a user: left out of ``--help`` and ``imagent help``


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imagent",
        description="Index your pictures and find them again by describing them. Everything runs on this computer. "
                    "Run it with no command to open a menu.")
    parser.add_argument("--version", action="version", version=f"imagent {config.APP_VERSION}")
    commands = parser.add_subparsers(dest="command", metavar="command", title="commands")

    search = commands.add_parser("search", help="find pictures by describing them", description="Show the pictures that best match a description.")
    search.add_argument("query", nargs="*", help="what to look for, for example: red car at night. "
                                                 "Leave it out to keep searching until you type exit")
    detail = search.add_mutually_exclusive_group()
    detail.add_argument("--full", dest="full", action="store_const", const=True, default=None,
                        help="show each picture's full description instead of its one-line summary (for this search; the usual one is set in settings)")
    detail.add_argument("--short", dest="full", action="store_const", const=False, default=None,
                        help="show each picture's one-line summary instead of its full description (for this search; the usual one is set in settings)")

    scan = commands.add_parser("scan", help="scan the folders you added and index their pictures",
                               description="Scan every folder you added for new or changed pictures, then index them. "
                                           "Add a folder with: add \"folder path\".")
    add = commands.add_parser("add", help="add a folder, then scan and index it",
                              description="Add a folder to the folders that are scanned, scan it, then index its pictures. "
                                          "A folder added before is scanned again.")
    add.add_argument("folder", nargs="?", help="the folder to add (without it you pick one from a list of suggestions)")

    commands.add_parser("failed", help="list the pictures that could not be indexed",
                        description="List the pictures that could not be indexed, with the reason for each.")
    commands.add_parser("forget", help="forget the deleted pictures Imagent remembers",
                        description="Delete what Imagent remembers about pictures that were deleted (their descriptions and search data), after two confirmations. "
                                    "Your indexed pictures are not touched.")
    delete = commands.add_parser("delete", help="remove folders from the scan list, and what was indexed from them",
                                 description="Remove folders from the scan list and delete what was indexed from them, after showing what will be lost and two questions. "
                                             "Your pictures are never touched. You can choose to keep the analysis, so adding a folder again does not analyse its pictures again.")
    delete.add_argument("folder", nargs="*", help="the folders to remove from the scan list; put a path with spaces in quotes (without any, you choose from the folders you added)")
    commands.add_parser("settings", help="change how Imagent behaves, or uninstall it",
                        description="Open a menu to have Imagent scan and index by itself (on macOS), and to change how many deleted pictures it remembers, and whether a search shows the summary or the full description. "
                                    "It also holds Uninstall.")
    setup = commands.add_parser("setup", help="choose the models and prepare this computer (once)",
                        description="Check Ollama, download and lock the three models, and measure this computer. "
                                    "Run it once after installing. Run again, it shows the models and restores a missing one.")
    setup.add_argument("--replay", action="store_true", help=argparse.SUPPRESS)  # development: see the first-time setup again without losing the models
    commands.add_parser("help", help="explain each command briefly",
                        description="Explain each command briefly, with an example of how to run it.")
    scheduled = commands.add_parser(SCHEDULED_RUN, description="Scan every folder and index what is found, without asking anything.")  # no help=: it is not listed
    instead = scheduled.add_mutually_exclusive_group()
    instead.add_argument("--now", action="store_true", help="do a run now, whatever the schedule says")
    instead.add_argument("--check-folders", action="store_true", help="only check that the folders may be read")
    commands.add_parser("uninstall", help="remove Imagent's data and models",
                        description="Delete the index, Imagent's data folder and the models it downloaded, after three confirmations.")
    return parser


def _set_up_first() -> None:
    """Run setup before the command (or the menu) if it has not been done, so the user is told at the start, not after the command has done its work.

    Setup ends the program if it fails or is cancelled, so the command or menu only runs once Imagent is set up."""
    from imagent.commands import menu
    if menu.needs_setup():
        from imagent.commands import setup
        setup.say("\nImagent is not set up yet, so setup starts now.")
        run_cli(setup.main, cancelled=setup.CANCELLED)


def main(argv: list[str] | None = None) -> None:
    """Run the command, and however it ends (done, a message, Ctrl+C, ``--help``) leave a blank line before the shell's prompt."""
    try:
        _run(argv)
    except SystemExit as stop:
        if sys.stdout.isatty() and isinstance(stop.code, str):  # Python would print this message after the gap, so it is printed here, before it
            print(stop.code, file=sys.stderr)
            stop = SystemExit(1)
        leave_a_gap()
        raise stop
    leave_a_gap()


def _locked_model_names() -> dict | None:
    """The models this computer is set up with, as setup's input boxes take them (the name a user types, not Imagent's pinned copy), or None if there are none."""
    import sqlite3
    try:
        conn = sqlite3.connect(f"{config.DB_PATH.as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            row = conn.execute("SELECT vlm_model, embedding_model, judge_model FROM model_settings WHERE id = 1").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    if not row:
        return None
    pins = config.load_install_record().get("pinned_models")
    pins = pins if isinstance(pins, dict) else {}
    vlm, embedding, text = (pins.get(name, name) for name in row)
    return {"vlm": vlm, "embedding": embedding, "text": text}


def _replay_setup() -> None:
    """Development: run setup as on a first install, against a throwaway data folder, so nothing already set up is touched.

    The real data folder is left alone, and the Ollama program and models Imagent already downloaded (the tools folder) are reused,
    so setup shows every step but downloads nothing. The model boxes start filled with the models already set up, so Enter is enough.
    The throwaway folder is deleted when setup ends."""
    import json
    import shutil
    import tempfile
    from pathlib import Path
    from imagent.commands import setup
    models = _locked_model_names()  # read before the paths are switched
    home = Path(tempfile.mkdtemp(prefix="imagent-replay-"))
    if models:
        (home / "config.json").write_text(json.dumps({setup.PENDING_MODELS_KEY: models}), encoding="utf-8")  # the same way an unfinished setup shows its models again
    config.IMAGENT_HOME, config.DB_PATH, config.CONFIG_PATH = home, home / "imagent.db", home / "config.json"  # TOOLS_DIR stays: it was fixed at import
    setup.say(f"Replaying setup with an empty data folder ({home}); your real one is untouched. Models already downloaded are reused.", "fg:ansimagenta")
    try:
        run_cli(setup.main, cancelled=setup.CANCELLED)
    finally:
        shutil.rmtree(home, ignore_errors=True)


def _show_header() -> None:
    """The IMAGENT banner, printed once here, before the command or the menu runs, so nothing that runs later (the menu that opens at the end of a
    scan or of setup) prints it again. Not when the output is not a terminal: a script reads the command's output, not a banner."""
    if sys.stdout.isatty():
        from imagent.commands import menu
        make_output_safe()
        menu.show_header()


def _show_schedule_news(offer: bool) -> None:
    """What became of the scheduled runs, under the banner: in a terminal only, and not again in a command the menu started."""
    from imagent.commands import menu
    if sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get(menu.FROM_MENU_ENV):
        from imagent.commands import schedule_news
        schedule_news.show(offer)


def _run(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _show_header()
    if args.command == "setup" and args.replay:
        _replay_setup()
        return
    if args.command == "add" and not args.folder and sys.stdin.isatty():
        from imagent.pipeline import folder_picker
        folder_picker.start_listing()  # the folders are listed while setup (if it runs) and the user's typing go on
    if args.command == SCHEDULED_RUN:  # before setup is looked at: nobody is there to go through it, so the run records that it is missing
        if args.check_folders:
            from imagent.commands import schedule_settings
            run_cli(schedule_settings.write_check_result)
        else:
            from imagent.commands import scheduled
            run_cli(lambda: scheduled.main(now=args.now))
        return
    if args.command not in ("setup", "uninstall", "help"):  # setup is the fix itself, uninstall must work on a broken install, and help needs nothing
        _set_up_first()
        _show_schedule_news(offer=args.command is None)
    if args.command == "search":
        from imagent.commands import search
        run_cli(lambda: search.main(" ".join(args.query), full=args.full), cancelled="Search cancelled.")
    elif args.command == "add":
        from imagent.commands import scan
        run_cli(lambda: scan.add(args.folder))
    elif args.command == "scan":
        from imagent.commands import scan
        run_cli(scan.main)
    elif args.command == "delete":
        from imagent.commands import delete
        run_cli(lambda: delete.main(args.folder), cancelled=delete.CANCELLED)
    elif args.command == "failed":
        from imagent.commands import failed
        run_cli(failed.main)
    elif args.command == "forget":
        from imagent.commands import forget
        run_cli(forget.main, cancelled=forget.CANCELLED)
    elif args.command == "settings":
        from imagent.commands import settings
        run_cli(settings.main, cancelled=settings.CANCELLED)
    elif args.command == "setup":
        from imagent.commands import setup
        run_cli(setup.main, cancelled=setup.CANCELLED)
        from imagent.commands import menu  # setup ends the program if it fails or is cancelled, so the menu opens only once it is done
        run_cli(menu.main)
    elif args.command == "help":
        from imagent.commands import help as show_help
        run_cli(show_help.main)
    elif args.command == "uninstall":
        from imagent.commands import uninstall
        run_cli(uninstall.main, cancelled=uninstall.CANCELLED)
    else:
        from imagent.commands import menu
        run_cli(menu.main)
