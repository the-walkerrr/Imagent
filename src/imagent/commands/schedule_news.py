"""
imagent/commands/schedule_news.py — Imagent: what became of the scheduled runs since the user last looked, told under the banner.

``cli.py`` calls ``show`` when Imagent is opened in a terminal. This is also where runs that never happened are found out: a computer that
was off cannot record that it missed one. Each run is told once; it stays in the history. A missed run is never made up for by itself: when the menu is about to
open the user is asked whether to do it now, and until then it is mentioned each time.

Nothing heavy is imported here (it runs before every command); the run itself is only imported when the user asks for it.
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timezone

import questionary

from imagent import config
from imagent.commands.menu import STYLE
from imagent.db.connection import DatabaseProblem, init_db
from imagent.db.operations import add_run, close_crashed_runs, get_schedule, last_planned_run, mark_runs_seen, unseen_runs
from imagent.os_specific import scheduler
from imagent.pipeline.locking import is_running
from imagent.pipeline.schedule import DONE, LATEST_START, MISSED, MISSED_REASON, RUNNING, Outcome, Schedule, show_moment

SHOWN = 3        # how many runs are told one by one; the older ones are only counted
MOST_MISSED = 30  # after a long absence only the latest ones are recorded


def show(offer: bool) -> None:
    """Tell what is new; with ``offer``, also ask whether to do a missed run now, and do it. Database trouble is left to the command that follows to report."""
    if not config.DB_PATH.exists():
        return
    try:
        conn = init_db(str(config.DB_PATH))
        try:
            run_wanted = _show(conn, offer)
        finally:
            conn.close()
    except (DatabaseProblem, sqlite3.Error, OSError):
        return
    if run_wanted:
        from imagent.commands import scheduled
        scheduled.run_now()
        questionary.print("")


def _show(conn: sqlite3.Connection, offer: bool) -> bool:
    going_on = is_running("scheduled-run")
    with conn:
        if not going_on:
            close_crashed_runs(conn)
        note_missed_runs(conn, datetime.now(timezone.utc))
    news = unseen_runs(conn)
    missed = [run for run in news if run["status"] == MISSED]
    ended = [run for run in news if run["status"] not in (MISSED, RUNNING)]
    row = get_schedule(conn)
    job_is_gone = bool(row and row["enabled"] and scheduler.supported() and not scheduler.is_installed())
    if job_is_gone:  # removed by hand, or by its own script while Imagent was being reinstalled
        questionary.print("Scheduled indexing is on, but this computer no longer has its job, so nothing will start. "
                          "Turn it off and on again in Settings.", style="bold")
    if going_on:
        questionary.print("A scheduled run is going on now.")
    for run in ended[:SHOWN]:
        outcome = Outcome.from_row(run)
        questionary.print(f"Scheduled run of {_when(run)} {outcome.headline(ended=bool(run['ended_at']))}", style="" if outcome.status == DONE else "bold")
        if outcome.reason:
            questionary.print(f"  {outcome.reason}")
    if len(ended) > SHOWN:
        questionary.print(f"… and {len(ended) - SHOWN} earlier scheduled run(s).")
    if missed:
        which = f"The scheduled run of {_when(missed[0])} was missed." if len(missed) == 1 else \
            f"{len(missed)} scheduled runs were missed, the last one on {_when(missed[0])}."
        questionary.print(f"{which} {missed[0]['reason']}", style="bold")
    ask = bool(missed) and offer and not going_on and not is_running("indexing")
    wanted = ask and _ask_run_now()
    with conn:
        mark_runs_seen(conn, [run["run_id"] for run in ended + (missed if ask else [])])
    if going_on or news or job_is_gone:
        questionary.print("")
    return wanted


def _ask_run_now() -> bool:
    answer = questionary.confirm("Scan and index your pictures now?", default=False, qmark="▌", style=STYLE).ask()
    if answer is None:  # Ctrl+C; questionary already said so
        sys.exit(1)
    return answer


def _when(run: dict) -> str:
    return show_moment(datetime.fromisoformat(run["planned_at"] or run["started_at"]))


def note_missed_runs(conn: sqlite3.Connection, now: datetime) -> None:
    """Record as missed every planned run since the last recorded one whose time to start is over. The caller commits."""
    row = get_schedule(conn)
    if row is None or not row["enabled"]:
        return
    schedule = Schedule.from_row(row)
    last = last_planned_run(conn)
    since = max(schedule.changed_at, datetime.fromisoformat(last)) if last else schedule.changed_at
    for planned in schedule.planned(since, now - LATEST_START)[-MOST_MISSED:]:
        add_run(conn, planned, None, Outcome(MISSED, MISSED_REASON))
