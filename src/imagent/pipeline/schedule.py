"""
imagent/pipeline/schedule.py — When scheduled runs are planned, and how one ended.

Only the arithmetic and the wording, with no database and no model library, so it can be used every time Imagent starts.
Times of day are the computer's local time, as the user chose them; moments are stored in UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

RUNNING = "running"    # it is going on, or it ended so abruptly that nothing could be recorded (see db/operations.close_crashed_runs)
DONE = "done"          # every folder was scanned and everything that could be indexed was
STOPPED = "stopped"    # it ended before that, at the stop time or because someone interrupted it
SKIPPED = "skipped"    # nothing was started, and nothing is wrong with Imagent
MISSED = "missed"      # its time passed without it, or it was started too late
FAILED = "failed"      # something went wrong

LATEST_START = timedelta(minutes=15)  # a run started later than this after its time is not done: the schedule is there to keep it to those hours
EARLIEST_START = timedelta(minutes=1)  # how far a scheduler's clock may be ahead of the time it was given
MISSED_REASON = "The computer was off or asleep at that time, or nobody was logged in."
CRASHED_REASON = "It ended without finishing: the computer was turned off or restarted, or Imagent was closed."


@dataclass
class Outcome:
    """How a scheduled run ended. It holds counts and a reason; the counts are safe to show anywhere (a notification), the reason may name a file."""
    status: str
    reason: str = ""  # why, for every status but DONE
    indexed: int = 0
    failed: int = 0   # images that were tried and could not be indexed
    waiting: int = 0  # images still queued at the end (one that failed can be among them, when it has tries left)
    kept: int = 0     # indexed images that are gone from their folder, and whose index was kept because they are most of it
    unreadable_folders: int = 0

    @classmethod
    def from_row(cls, row: dict) -> Outcome:
        return cls(**{name: row[name] for name in ("status", "reason", "indexed", "failed", "waiting", "kept", "unreadable_folders")})

    def headline(self, ended: bool = True) -> str:
        """The status, with the counts when there are any to tell: not for a run that was not done, nor for one that crashed (``ended`` False),
        whose counts nobody knows."""
        if not ended or self.status in (SKIPPED, MISSED):
            return f"{self.status}."
        parts = [f"{self.indexed} indexed", f"{self.failed} failed", f"{self.waiting} still queued"]
        if self.kept:
            parts.append(f"{self.kept} missing but kept in the index")
        if self.unreadable_folders:
            parts.append(f"{self.unreadable_folders} folder(s) could not be read")
        return f"{self.status}: {', '.join(parts)}."


@dataclass(frozen=True)
class Schedule:
    """The days and hours the user chose: a run is planned at ``start`` on each of ``days`` (0 is Monday) and ends at the next ``stop``."""
    enabled: bool
    days: frozenset[int]
    start: time
    stop: time
    changed_at: datetime  # nothing was planned before the schedule was made, changed or turned on

    @classmethod
    def from_row(cls, row: dict) -> Schedule:
        return cls(bool(row["enabled"]), frozenset(int(day) for day in row["days"]), time.fromisoformat(row["start_time"]),
                   time.fromisoformat(row["stop_time"]), datetime.fromisoformat(row["changed_at"]))

    def planned(self, after: datetime, until: datetime) -> list[datetime]:
        """Every planned start later than ``after`` and not later than ``until``, the earliest first, in UTC."""
        day, last = after.astimezone().date(), until.astimezone().date()
        found = []
        while day <= last:
            if day.weekday() in self.days:
                moment = datetime.combine(day, self.start).astimezone(timezone.utc)
                if after < moment <= until:
                    found.append(moment)
            day += timedelta(days=1)
        return found

    def due(self, now: datetime) -> datetime | None:
        """The planned start that a run started ``now`` is for: the latest one, however long ago; None when none has come yet."""
        until = now + EARLIEST_START
        found = self.planned(max(self.changed_at, until - timedelta(days=8)), until)
        return found[-1] if found else None

    def stop_for(self, planned: datetime) -> datetime:
        """When the run planned for ``planned`` must end: the first time after it that the clock shows ``stop``, which can be the next day."""
        start = planned.astimezone()
        day = start.date() if self.stop > start.time().replace(tzinfo=None) else start.date() + timedelta(days=1)
        return datetime.combine(day, self.stop).astimezone(timezone.utc)


def show_moment(moment: datetime) -> str:
    """``Fri 26 Dec, 23:00``, in the computer's local time."""
    return moment.astimezone().strftime("%a %d %b, %H:%M")
