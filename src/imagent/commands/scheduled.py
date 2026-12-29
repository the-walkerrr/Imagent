"""
imagent/commands/scheduled.py — Imagent: the run the computer's scheduler starts (``imagent scheduled-run``, a hidden command).

It does what ``imagent scan`` does, with nobody there to answer, so it never asks anything:
  * what is pending is indexed;
  * when most pictures of a folder are gone, their index is kept (and counted in the result);
  * images that failed for the computer's trouble are not tried again with lower settings; they stay queued;
  * the folders are scanned again after indexing, and what is pending then is indexed once more, at most;
  * without setup, or without any folder, it ends at once.
It ends between two pictures once the schedule's stop time has come; the rest stays queued for the next run.

However a planned run ends, it has one row in ``scheduled_runs`` that says how and why. It is never started again by itself: the next
time the user opens Imagent they are told (see schedule_news.py), and ``run_now`` does it when they ask for it.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

from imagent import config
from imagent.commands import menu, scan
from imagent.db.connection import DatabaseProblem, describe_db_error, init_db
from imagent.db.operations import add_run, close_crashed_runs, finish_run, get_schedule
from imagent.os_specific import power
from imagent.pipeline.console import make_output_safe, save_traceback, window_was_closed
from imagent.pipeline.locking import AlreadyRunning, is_running, single_instance
from imagent.pipeline.schedule import DONE, FAILED, LATEST_START, MISSED, RUNNING, SKIPPED, STOPPED, Outcome, Schedule, show_moment
from imagent.vlm.client import end_normally_when_killed

LOCK = "scheduled-run"  # held for as long as a scheduled run goes on, so a row that says it is running with nobody holding this is one that crashed

TIME_IS_UP = "The stop time came before everything was indexed."
INTERRUPTED = "It was interrupted."
CLOSED = "It was closed before it ended."
NOT_SET_UP = f"Imagent is not set up yet. Run: {config.SETUP_COMMAND}"
ON_BATTERY = "The computer was running on its battery."
SECOND_RUN = "The scheduled run before it was still going on."


def main(now: bool = False) -> None:
    """Do the run that is due (or, with ``now``, one the user asked for in settings) and say how it ended; the exit code is 1 when it failed."""
    make_output_safe()
    end_normally_when_killed()  # a closed window or a shutdown is then recorded as such
    if now:
        run_now()
        return
    with _nobody_there():
        outcome = run_due(datetime.now(timezone.utc))
    _say(outcome)
    if outcome.status == FAILED:
        sys.exit(1)


def run_now() -> None:
    """Do a run in this window because the user asked for it, with no stop time, and say how it ended."""
    try:
        with single_instance(LOCK, "A scheduled run"), _nobody_there():
            outcome = _recorded_run(None, None)
    except AlreadyRunning as exc:
        print(f"\n{exc}")
        return
    _say(outcome)


def _say(outcome: Outcome) -> None:
    print(f"\nScheduled run {outcome.headline()}" + (f"\n{outcome.reason}" if outcome.reason else ""))


@contextmanager
def _nobody_there():
    """Nothing can be typed while the block runs: the window is a real terminal, where a question overlooked in here would wait all night."""
    with open(os.devnull, encoding="utf-8") as nobody:
        typed, sys.stdin = sys.stdin, nobody
        try:
            yield
        finally:
            sys.stdin = typed


@contextmanager
def _database():
    """The database, open for one transaction."""
    conn = init_db(str(config.DB_PATH))
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def run_due(now: datetime) -> Outcome:
    """Do the run the schedule planned for ``now`` and record it, or record why it is not done. A planned run is only ever recorded once."""
    if not config.DB_PATH.exists():  # opening it would create it, and leave a data folder behind after an uninstall
        return Outcome(SKIPPED, NOT_SET_UP)
    try:
        with _database() as conn:
            row = get_schedule(conn)
        schedule = Schedule.from_row(row) if row else None
        if schedule is None or not schedule.enabled:
            return Outcome(SKIPPED, "Scheduled indexing is turned off.")
        planned = schedule.due(now)
        if planned is None:
            return Outcome(SKIPPED, "No run is planned for now.")
        try:
            with single_instance(LOCK, "A scheduled run"):
                if now - planned > LATEST_START:
                    return _record_without_running(planned, Outcome(
                        MISSED, f"It was planned for {show_moment(planned)} and could only start at {show_moment(now)}, which is too late."))
                if power.on_battery():
                    return _record_without_running(planned, Outcome(SKIPPED, ON_BATTERY))
                return _recorded_run(planned, schedule.stop_for(planned))
        except AlreadyRunning:
            return _record_without_running(planned, Outcome(SKIPPED, SECOND_RUN))
    except DatabaseProblem as exc:
        return Outcome(FAILED, f"{exc}")
    except sqlite3.Error as exc:
        return Outcome(FAILED, describe_db_error(exc))


def _record_without_running(planned: datetime, outcome: Outcome) -> Outcome:
    with _database() as conn:
        add_run(conn, planned, None, outcome)
    return outcome


def _recorded_run(planned: datetime | None, stop_at: datetime | None) -> Outcome:
    """``run`` with its row in ``scheduled_runs``: written before it starts, so a crash leaves a trace, and completed when it ends.
    The caller holds ``LOCK``. ``planned`` is None for a run the user asked for."""
    with _database() as conn:
        close_crashed_runs(conn)
        run_id = add_run(conn, planned, datetime.now(timezone.utc), Outcome(RUNNING))
    if run_id is None:
        return Outcome(SKIPPED, "The run planned for this time was recorded before.")
    with power.keep_awake():
        outcome = run(stop_at)
    try:
        with _database() as conn:
            finish_run(conn, run_id, outcome, seen=planned is None)
    except (DatabaseProblem, sqlite3.Error) as exc:
        print(f"\nHow this run ended could not be recorded: {exc}")
    return outcome


def run(stop_at: datetime | None = None) -> Outcome:
    """Scan every added folder and index what is pending, until ``stop_at``. Whatever goes wrong is in the outcome; nothing is raised."""
    outcome = Outcome(DONE)
    progress = scan.Unattended(stop_at)
    had_terminal = sys.stdout.isatty()
    try:
        if menu.needs_setup():
            return Outcome(SKIPPED, NOT_SET_UP)
        if is_running("indexing"):
            return Outcome(SKIPPED, "Indexing was already running in another window.")
        _scan_and_index(outcome, progress)
    except AlreadyRunning as exc:  # indexing was started elsewhere meanwhile
        outcome.status, outcome.reason = SKIPPED, f"{exc}"
    except KeyboardInterrupt:
        outcome.status, outcome.reason = STOPPED, INTERRUPTED
    except SystemExit as stop:  # how scan.py ends when it cannot go on; the message is the code, or was printed and kept in ``progress``
        if progress.interrupted:
            outcome.status, outcome.reason = STOPPED, INTERRUPTED
        elif progress.problem or isinstance(stop.code, str):
            outcome.status, outcome.reason = FAILED, progress.problem or stop.code
        else:  # the window was closed, or the computer is shutting down (vlm/client.py turns the signal into this)
            outcome.status, outcome.reason = STOPPED, CLOSED
    except DatabaseProblem as exc:
        outcome.status, outcome.reason = FAILED, f"{exc}"
    except sqlite3.Error as exc:
        outcome.status, outcome.reason = FAILED, describe_db_error(exc)
    except Exception as exc:
        if window_was_closed(exc, had_terminal):
            outcome.status, outcome.reason = STOPPED, CLOSED
        else:
            save_traceback()
            outcome.status, outcome.reason = FAILED, f"Something unexpected went wrong ({type(exc).__name__}: {exc})."
    outcome.indexed, outcome.failed = len(progress.indexed), len(progress.failed)
    try:
        outcome.waiting = scan.pending_count()
    except (DatabaseProblem, sqlite3.Error):
        pass  # the database is what went wrong; the reason says so
    return outcome


def _scan_and_index(outcome: Outcome, progress: scan.Unattended) -> None:
    saved = scan.added_folders()
    if not saved:
        outcome.status, outcome.reason = SKIPPED, f'No folders have been added yet. Run: {config.ADD_COMMAND} "folder path"'
        return
    for _ in range(2):  # the second time for pictures that changed or were added meanwhile, or failed for a reason that may have passed
        everything_scanned = _scan_all(saved, outcome, progress)
        if everything_scanned and scan.pending_count() == 0:
            return
        if not progress.time_is_up():  # checked before the models are loaded, which can take minutes
            scan.run(unattended=progress)
        if progress.time_is_up():
            if not everything_scanned or scan.pending_count():
                outcome.status, outcome.reason = STOPPED, TIME_IS_UP
            return


def _scan_all(saved: list[str], outcome: Outcome, progress: scan.Unattended) -> bool:
    """Scan the added folders and put what is wrong with them in ``outcome``; False when the stop time came before the last one."""
    folders = scan.scannable(saved)
    if not folders:
        sys.exit("None of the folders added before can be read.")
    outcome.kept, outcome.unreadable_folders = 0, len(saved) - len(folders)
    scan.requeue_readable_pictures()
    for folder in folders:
        if progress.time_is_up():
            return False
        counts = scan.scan_and_report(folder, ask=False)
        outcome.kept += counts["delete_blocked"]
        outcome.unreadable_folders += counts["unreadable_dirs"]
    print()
    return True
