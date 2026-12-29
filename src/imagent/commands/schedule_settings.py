"""
imagent/commands/schedule_settings.py — Imagent: "Scheduled indexing" in the settings menu: when pictures are scanned and indexed by themselves.

As in the other settings everything is picked from a list. The schedule is kept in the database, and the computer's own scheduler
(os_specific/scheduler.py) is told about it each time it changes; it is only saved once the scheduler has accepted it.

Turning it on also deals with what would keep a run from happening, while the user is there to do something about it: a computer that goes to sleep
by itself, and folders that macOS does not let a scheduled run read. Those are read once in a window like the one a run gets, so that macOS asks for its
permission now and not at night, when nobody answers. A folder added later is checked in the same way (``check_new_folder``).
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time
from datetime import datetime
from pathlib import Path

import questionary

from imagent import config
from imagent.commands.menu import BACK
from imagent.commands.settings import done, select
from imagent.db.connection import init_db
from imagent.db.operations import get_schedule, list_roots, recent_runs, set_schedule
from imagent.os_specific import power, scheduler
from imagent.pipeline.locking import is_running
from imagent.pipeline.schedule import Outcome, Schedule, show_moment

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
DAY_SETS = (("Every day", frozenset(range(7))), ("Monday to Friday", frozenset(range(5))), ("Saturday and Sunday", frozenset((5, 6))))
DEFAULT_START, DEFAULT_STOP = "23:00", "07:00"
PAST_RUNS_SHOWN = 15
CHECK_SECONDS = 180  # how long the folder check is waited for: the user has to read and answer what macOS asks
CHECK_RESULT = "folder_check.json"

TURN_ON, TURN_OFF, DAYS, HOURS, RUN_NOW, PAST_RUNS, CHECK = "on", "off", "days", "hours", "run now", "past runs", "check"


def read() -> tuple[Schedule | None, list[dict]]:
    """The schedule (None: never set) and the latest runs."""
    conn = init_db(str(config.DB_PATH))
    try:
        row = get_schedule(conn)
        return (Schedule.from_row(row) if row else None), recent_runs(conn, PAST_RUNS_SHOWN)
    finally:
        conn.close()


def days_label(days: frozenset[int]) -> str:
    for name, those in DAY_SETS:
        if days == those:
            return name
    return ", ".join(DAY_NAMES[day][:3] for day in sorted(days))


def hours_label(schedule: Schedule) -> str:
    return f"{schedule.start:%H:%M} to {schedule.stop:%H:%M}"


def label(schedule: Schedule | None) -> str:
    """The schedule in a few words, as the settings menu shows it."""
    return "Off" if schedule is None or not schedule.enabled else f"{days_label(schedule.days)}, {hours_label(schedule)}"


def main() -> None:
    """The menu of scheduled indexing, again after each choice, until Back."""
    chosen = None
    while True:
        schedule, runs = read()
        on = schedule is not None and schedule.enabled
        entries = [(f"{'Days':<20}{days_label(schedule.days)}", DAYS), (f"{'Hours':<20}{hours_label(schedule)}", HOURS), ("Run now", RUN_NOW),
                   ("Check access to the folders", CHECK)] if on else [("Turn on", TURN_ON)]
        entries += [*([("Past runs", PAST_RUNS)] if runs else []), *([("Turn off", TURN_OFF)] if on else []), ("Back", BACK)]
        values = [value for _, value in entries]
        chosen = select("Scheduled indexing", [questionary.Choice(title, value=value) for title, value in entries],
                        default=chosen if chosen in values else None,
                        note="Imagent scans your folders and indexes what is new by itself, at the hours you choose.\n"
                             "What is not finished at the end of those hours is continued the next time.")
        if chosen == BACK:
            return
        if chosen == TURN_ON:
            turn_on(schedule)
        elif chosen == TURN_OFF:
            turn_off(schedule)
        elif chosen == DAYS:
            days = ask_days(schedule.days)
            if days is not None and apply(days, f"{schedule.start:%H:%M}", f"{schedule.stop:%H:%M}"):
                done(f"Imagent will run by itself: {label(read()[0])}.")
        elif chosen == HOURS:
            hours = ask_hours(f"{schedule.start:%H:%M}", f"{schedule.stop:%H:%M}")
            if hours is not None and apply(schedule.days, *hours):
                done(f"Imagent will run by itself: {label(read()[0])}.")
        elif chosen == RUN_NOW:
            run_now()
        elif chosen == PAST_RUNS:
            show_past_runs(runs)
        elif chosen == CHECK:
            check_folders()


# --- Choosing the days and hours -------------------------------------------------

def ask_days(current: frozenset[int]) -> frozenset[int] | None:
    """The days picked, or None for Back."""
    choose = "choose"
    picked = select("On which days?", [questionary.Choice(name, value=those) for name, those in DAY_SETS]
                    + [questionary.Choice("Choose the days", value=choose), questionary.Choice("Back", value=BACK)],
                    default=current if current in [those for _, those in DAY_SETS] else choose)
    if picked == BACK:
        return None
    if picked != choose:
        return picked
    days = questionary.checkbox("Which days?", choices=[questionary.Choice(name, value=day, checked=day in current) for day, name in enumerate(DAY_NAMES)],
                                validate=lambda chosen: bool(chosen) or "Pick at least one day.", qmark="▌", pointer="»",
                                instruction="(space picks a day, Enter ends)").ask()
    return None if days is None else frozenset(days)  # None: Ctrl+C; nothing is changed


def ask_hours(start: str, stop: str) -> tuple[str, str] | None:
    """The start and the stop time picked, as HH:MM, or None for Back."""
    hours = [f"{hour:02d}:00" for hour in range(24)]
    back = questionary.Choice("Back", value=BACK)
    new_start = select("When should it start?", [*(questionary.Choice(hour, value=hour) for hour in hours), back], default=start,
                       note="Choose hours when you do not use this computer.")
    if new_start == BACK:
        return None
    first = hours.index(new_start) + 1
    after = [hour for hour in hours[first:] + hours[:first] if hour != new_start]  # in the order they come after the start
    new_stop = select("When must it stop?", [*(questionary.Choice(hour if hour > new_start else f"{hour} (next day)", value=hour) for hour in after), back],
                      default=stop if stop in after else after[0], note="The picture being indexed at that time is finished first.")
    return None if new_stop == BACK else (new_start, new_stop)


def apply(days: frozenset[int], start: str, stop: str) -> bool:
    """Give the computer's scheduler the new times, then save them. False, with the reason told, when the scheduler refused; what was set before then
    may be gone from it too, so the schedule is saved as off."""
    hour, minute = map(int, start.split(":"))
    try:
        scheduler.install(config.IMAGENT_HOME, days, hour, minute)
    except scheduler.SchedulerError as exc:
        _save(False, days, start, stop)
        questionary.print(f"\nScheduled indexing could not be turned on. {exc}", style="bold")
        return False
    _save(True, days, start, stop)
    return True


def _save(enabled: bool, days: frozenset[int], start: str, stop: str) -> None:
    conn = init_db(str(config.DB_PATH))
    try:
        with conn:
            set_schedule(conn, enabled, days, start, stop)
    finally:
        conn.close()


def turn_on(before: Schedule | None) -> None:
    days = ask_days(before.days if before else DAY_SETS[0][1])
    if days is None:
        return
    hours = ask_hours(f"{before.start:%H:%M}" if before else DEFAULT_START, f"{before.stop:%H:%M}" if before else DEFAULT_STOP)
    if hours is None or not apply(days, *hours):
        return
    done(f"Imagent will run by itself: {label(read()[0])}.")
    say_what_it_needs()
    check_folders()


def turn_off(schedule: Schedule) -> None:
    try:
        scheduler.remove()
    except scheduler.SchedulerError as exc:
        questionary.print(f"\nScheduled indexing could not be turned off. {exc}", style="bold")
        return
    _save(False, schedule.days, f"{schedule.start:%H:%M}", f"{schedule.stop:%H:%M}")
    done("Imagent will not run by itself any more.")


def say_what_it_needs() -> None:
    questionary.print("\nFor a run to happen, at that time this computer must be:\n"
                      "  - plugged in: on battery the run is skipped;\n"
                      "  - awake: do not close the lid;\n"
                      "  - logged in: do not log out.")
    if power.sleeps_when_plugged_in():
        questionary.print("\nThis computer goes to sleep by itself while it is plugged in, and would then miss its runs. To change that, turn on:\n"
                          f"  {power.how_to_stay_awake()}\nThe screen can still turn off.", style="bold")


def run_now() -> None:
    """Do a run in a window of its own, the way a scheduled one gets it, so the user can see that it works."""
    if is_running("indexing") or is_running("scheduled-run"):
        questionary.print("\nIndexing is already running in another window.")
        return
    try:
        scheduler.open_window(config.IMAGENT_HOME, "run-now", ("--now",), close_window=False)
    except scheduler.SchedulerError as exc:
        questionary.print(f"\nThe run could not be started. {exc}", style="bold")
        return
    done("The run was started in a new window. You can go on here meanwhile.")


def show_past_runs(runs: list[dict]) -> None:
    questionary.print("")
    for run in runs:
        when = show_moment(datetime.fromisoformat(run["planned_at"] or run["started_at"]))
        questionary.print(f"{when}{'' if run['planned_at'] else ' (started by you)'}: {Outcome.from_row(run).headline(ended=bool(run['ended_at']))}")
        if run["reason"]:
            questionary.print(f"  {run['reason']}", style="fg:#808080")


# --- May a scheduled run read the folders? ----------------------------------------

def unreadable(folders: list[str]) -> list[str]:
    """Those of ``folders``, and of the folders directly inside them, that exist and may not be read. Reading a protected folder is what makes macOS
    ask the user, and it waits for the answer. The folders inside count because of the ones macOS protects by themselves, such as Documents in the home folder."""
    refused = []
    for folder in folders:
        try:
            with os.scandir(folder) as entries:
                inside = sorted(entry.path for entry in entries if entry.is_dir(follow_symlinks=False) and not entry.name.startswith("."))
        except PermissionError:
            refused.append(folder)
            continue
        except OSError:  # not there now (a scan says so)
            continue
        for path in inside:
            try:
                with os.scandir(path) as entries:
                    next(entries, None)
            except PermissionError:
                refused.append(path)
            except OSError:
                pass
    return refused


def _added_folders() -> list[str]:
    conn = init_db(str(config.DB_PATH))
    try:
        return [root["path"] for root in list_roots(conn)]
    finally:
        conn.close()


def write_check_result() -> None:
    """What the check window runs (``imagent scheduled-run --check-folders``): read the folders and leave the answer for the window that waits for it."""
    print("\nChecking that scheduled runs may read your folders. If macOS asks, choose Allow.")
    refused = unreadable(_added_folders())
    result = config.IMAGENT_HOME / CHECK_RESULT
    unfinished = result.with_suffix(".tmp")
    unfinished.write_text(json.dumps(refused), encoding="utf-8")
    os.replace(unfinished, result)  # in one step, so it is never read half written


def _check_in_window() -> list[str] | None:
    """The folders a scheduled run may not read, asked in a window like the one it gets; None when no answer came."""
    result = config.IMAGENT_HOME / CHECK_RESULT
    result.unlink(missing_ok=True)
    scheduler.open_window(config.IMAGENT_HOME, "check-folders", ("--check-folders",), close_window=True)
    end = time.monotonic() + CHECK_SECONDS
    while time.monotonic() < end:
        if result.exists():
            try:
                return json.loads(result.read_text(encoding="utf-8"))
            finally:
                result.unlink(missing_ok=True)
        time.sleep(0.3)
    return None


def check_folders() -> None:
    """Check that scheduled runs may read the added folders, and help the user to allow it until they may or the user has enough."""
    if not _added_folders():
        return
    while True:
        questionary.print("\nChecking that scheduled runs may read your folders, in a Terminal window. If macOS asks, choose Allow…")
        try:
            refused = _check_in_window()
        except scheduler.SchedulerError as exc:
            questionary.print(f"\nThe check could not be done. {exc}", style="bold")
            return
        if refused is None:
            questionary.print("\nThe check did not finish. Run it again with: Check access to the folders", style="bold")
            return
        if not refused:
            done("Scheduled runs may read your folders.")
            return
        questionary.print("\nScheduled runs may not read:\n" + "\n".join(f"  {path}" for path in refused), style="bold")
        questionary.print("To allow it, open System Settings > Privacy & Security > Files & Folders, and turn on these folders under Terminal.")
        open_it, again, leave = "open", "again", "leave"
        answer = select("What would you like to do?", [questionary.Choice("Open System Settings, then check again", value=open_it),
                                                       questionary.Choice("Check again", value=again),
                                                       questionary.Choice("Leave it: these folders are not scanned at night", value=leave)])
        if answer == leave:
            return
        if answer == open_it:
            subprocess.run(["/usr/bin/open", "x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders"], check=False)
            select("Allow the folders in System Settings, then come back here.", [questionary.Choice("Check again", value=again)])


def check_new_folder() -> None:
    """After a folder was added: when scheduled indexing is on, check now that a run may read it. Trouble with this never stops the adding."""
    if not scheduler.supported():
        return
    try:
        schedule, _ = read()
        if schedule is not None and schedule.enabled:
            check_folders()
    except (sqlite3.Error, OSError, ValueError):
        pass
