#!/usr/bin/env python3
"""
imagent/commands/forget.py — Imagent: delete what it remembers about pictures that were deleted, after two confirmations.

Run by ``imagent forget``, and offered by Settings when something is remembered. It deletes the kept analyses of deleted pictures
(``deleted_analyses``). The indexed pictures, the folders and the user's choice of how many deleted pictures to remember are not touched,
so pictures deleted from now on are remembered again, up to that number.
"""

from __future__ import annotations

import sys

from imagent import config
from imagent.db.connection import init_db
from imagent.commands.uninstall import _bold  # the same look as the uninstall questions
from imagent.db.operations import clear_deleted_analyses, count_deleted_analyses, get_keep_deleted
from imagent.pipeline.console import make_output_safe
from imagent.pipeline.locking import AlreadyRunning, is_running, single_instance

CANCELLED = "Cancelled. Nothing was deleted."


def confirm_twice(remembered: int) -> bool:
    """Ask two different questions, worded like the uninstall ones; any wrong answer cancels everything."""
    print(f"\n  {_bold('Confirmation')}")
    if input("  1/2  Do you want to forget the deleted pictures above? Type yes: ").strip().lower() != "yes":
        return False
    if input("  2/2  How many deleted pictures will be forgotten? (see the number above): ").strip() != str(remembered):
        print("  That is not the number above.")
        return False
    return True


def main() -> None:
    make_output_safe()
    if not sys.stdin.isatty():
        sys.exit("Forgetting needs an interactive terminal. Run: imagent forget")
    if is_running("indexing"):  # said now, not after the confirmations: the lock is checked again when it is taken, in case one starts meanwhile
        sys.exit("Indexing is already running in another window. Wait for it to finish, then try again. Nothing was deleted.")

    conn = init_db(str(config.DB_PATH))
    try:
        remembered = count_deleted_analyses(conn)
        if not remembered:
            print("Imagent does not remember any deleted pictures.")
            return
        limit = get_keep_deleted(conn)  # None or 0: nothing is meant to be remembered, so there is no limit to show
        print(f"\n  {_bold('Deleted pictures remembered')}  {remembered}{f'/{limit}' if limit else ''}\n")
        print("  Imagent remembers deleted pictures, so it can skip them if they come back.")
        print("  Forgetting erases this, and they would be analysed again.")
        print("  This cannot be undone.")
        if not confirm_twice(remembered):
            sys.exit(f"\n{CANCELLED}")
        try:
            with single_instance("indexing", "Indexing"):  # a scan running now could remember more while this deletes
                with conn:
                    forgotten = clear_deleted_analyses(conn)
        except AlreadyRunning as exc:
            sys.exit(f"\n{exc} Nothing was deleted.")
        print(f"\n  ✓ Forgot {forgotten} deleted picture(s).")
    finally:
        conn.close()
