import contextlib
import io
import os
import sqlite3
import sys
import time as clock
import unittest
from datetime import datetime, time, timedelta, timezone
from unittest import mock

from imagent import cli, config
from imagent.commands import failed, menu, schedule_news, scheduled
from imagent.db.operations import add_run, finish_run, get_schedule, set_schedule, unseen_runs
from imagent.pipeline.locking import single_instance
from imagent.pipeline.schedule import CRASHED_REASON, Outcome, Schedule
from tests.support import IsolatedHome

UTC = timezone.utc


def moment(text: str) -> datetime:
    """A local time such as ``2026-12-26 23:00``."""
    return datetime.fromisoformat(text).astimezone()


def local(moments) -> list[str]:
    return [found.astimezone().strftime("%Y-%m-%d %H:%M") for found in moments]


class ScheduleTests(unittest.TestCase):
    """2026-12-26 is a Saturday."""

    def schedule(self, days=range(7), start="23:00", stop="07:00", changed="2026-01-01 00:00"):
        return Schedule(True, frozenset(days), time.fromisoformat(start), time.fromisoformat(stop), moment(changed))

    def test_only_the_chosen_days_are_planned(self):
        found = self.schedule(days=(4, 5)).planned(moment("2026-12-21 00:00"), moment("2027-01-02 12:00"))
        self.assertEqual(local(found), ["2026-12-25 23:00", "2026-12-26 23:00", "2027-01-01 23:00"])

    def test_the_first_moment_is_left_out_and_the_last_is_not(self):
        at = moment("2026-12-26 23:00")
        self.assertEqual(self.schedule().planned(at, at + timedelta(hours=1)), [])
        self.assertEqual(len(self.schedule().planned(at - timedelta(hours=1), at)), 1)

    def test_the_run_that_is_due_is_the_latest_one_planned(self):
        for now, due in (("2026-12-26 23:00", "2026-12-26 23:00"), ("2026-12-27 06:00", "2026-12-26 23:00"), ("2026-12-26 22:30", "2026-12-25 23:00")):
            self.assertEqual(local([self.schedule().due(moment(now))]), [due], now)

    def test_a_scheduler_that_is_a_little_early_starts_the_run_of_that_time(self):
        self.assertEqual(local([self.schedule().due(moment("2026-12-26 22:59") + timedelta(seconds=30))]), ["2026-12-26 23:00"])

    def test_nothing_is_due_before_the_first_planned_time_since_the_schedule_was_made(self):
        self.assertIsNone(self.schedule(changed="2026-12-26 23:05").due(moment("2026-12-26 23:06")))

    def test_the_stop_time_can_be_on_the_next_day_or_the_same(self):
        planned = moment("2026-12-31 23:00").astimezone(UTC)
        self.assertEqual(local([self.schedule().stop_for(planned)]), ["2027-01-01 07:00"])
        planned = moment("2026-12-26 09:00").astimezone(UTC)
        self.assertEqual(local([self.schedule(start="09:00", stop="17:30").stop_for(planned)]), ["2026-12-26 17:30"])

    @unittest.skipUnless(hasattr(clock, "tzset"), "the time zone cannot be changed for one test on Windows")
    def test_the_hours_stay_those_of_the_clock_when_it_changes(self):
        with mock.patch.dict(os.environ, {"TZ": "Europe/Berlin"}):
            clock.tzset()
            self.addCleanup(clock.tzset)  # after TZ is put back: cleanups run when the test is over
            schedule = self.schedule()
            before, after = schedule.planned(moment("2026-10-24 12:00"), moment("2026-10-26 12:00"))
            self.assertEqual(local([before, after]), ["2026-10-24 23:00", "2026-10-25 23:00"])
            self.assertEqual(after - before, timedelta(hours=25))
            self.assertEqual(schedule.stop_for(before) - before, timedelta(hours=9))


class StoredScheduleTests(IsolatedHome):
    def test_it_is_read_back_as_it_was_set(self):
        conn = self.connect()
        self.assertIsNone(get_schedule(conn))
        with conn:
            set_schedule(conn, True, {6, 0, 5}, "23:00", "07:00")
        schedule = Schedule.from_row(get_schedule(conn))
        self.assertEqual((schedule.enabled, schedule.days, schedule.start, schedule.stop), (True, {0, 5, 6}, time(23), time(7)))
        with conn:
            set_schedule(conn, False, {1}, "22:00", "23:00")
        self.assertFalse(Schedule.from_row(get_schedule(conn)).enabled)

    def test_a_schedule_that_makes_no_sense_is_refused(self):
        conn = self.connect()
        for days, start, stop in (((), "23:00", "07:00"), ((7,), "23:00", "07:00"), ((1,), "23:00", "23:00")):
            with self.assertRaises(sqlite3.IntegrityError), conn:
                set_schedule(conn, True, days, start, stop)

    def test_only_the_latest_runs_are_kept(self):
        conn = self.connect()
        with conn, mock.patch("imagent.db.operations._RUNS_KEPT", 3):
            for day in range(1, 6):
                add_run(conn, datetime(2026, 12, day, tzinfo=UTC), None, Outcome("missed"))
        self.assertEqual([run["planned_at"][:10] for run in unseen_runs(conn)], ["2026-12-05", "2026-12-04", "2026-12-03"])


class NewsTests(IsolatedHome):
    """What is told under the banner about the runs since the user last looked."""

    def setUp(self):
        super().setUp()
        self.conn = self.connect()
        self.now = datetime.now(UTC)
        patcher = mock.patch.object(schedule_news.scheduler, "supported", return_value=False)  # the job itself has its own test
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_job_that_is_gone_is_told_every_time_while_scheduling_is_on(self):
        for enabled, installed, told in ((True, False, True), (True, True, False), (False, False, False)):
            self.schedule(changed_ago=timedelta(minutes=30), enabled=enabled)
            with mock.patch.object(schedule_news.scheduler, "supported", return_value=True), \
                    mock.patch.object(schedule_news.scheduler, "is_installed", return_value=installed):
                self.assertEqual("no longer has its job" in self.tell(), told, (enabled, installed))

    def tell(self, offer=False, answer=False):
        """What ``show`` prints; ``self.asked`` and ``self.ran`` say whether it asked, and whether it started a run."""
        out = io.StringIO()
        with mock.patch.object(schedule_news.questionary, "print", side_effect=lambda text="", **kw: out.write(text + "\n")), \
                mock.patch.object(schedule_news.questionary, "confirm") as confirm, mock.patch.object(scheduled, "run_now") as run_now:
            confirm.return_value.ask.return_value = answer
            schedule_news.show(offer)
        self.asked, self.ran = confirm.called, run_now.called
        return out.getvalue()

    def schedule(self, changed_ago: timedelta, start_ago=timedelta(hours=1), enabled=True):
        start = (self.now - start_ago).astimezone()
        with self.conn:
            set_schedule(self.conn, enabled, range(7), start.strftime("%H:%M"), (start + timedelta(minutes=30)).strftime("%H:%M"))
            self.conn.execute("UPDATE schedule SET changed_at = ?", ((self.now - changed_ago).isoformat(),))

    def statuses(self):
        return [row["status"] for row in self.conn.execute("SELECT status FROM scheduled_runs ORDER BY planned_at")]

    def ended(self, days_ago, **outcome):
        planned = self.now - timedelta(days=days_ago)
        with self.conn:
            finish_run(self.conn, add_run(self.conn, planned, planned, Outcome("running")), Outcome(**outcome))

    def test_without_a_schedule_nothing_is_said(self):
        self.assertEqual(self.tell(offer=True), "")

    def test_without_a_database_none_is_made(self):
        with mock.patch.object(config, "DB_PATH", self.home / "other" / "imagent.db"):
            self.assertEqual(self.tell(), "")
        self.assertFalse((self.home / "other").exists())

    def test_a_run_that_ended_is_told_once(self):
        self.ended(1, status="stopped", reason="The stop time came.", indexed=214, failed=2, waiting=30)
        out = self.tell()
        self.assertIn("stopped: 214 indexed, 2 failed, 30 still queued.", out)
        self.assertIn("The stop time came.", out)
        self.assertEqual(self.tell(), "")

    def test_only_the_latest_are_told_one_by_one(self):
        for day in range(1, 6):
            self.ended(day, status="done", indexed=day)
        out = self.tell()
        self.assertEqual([f"{day} indexed" in out for day in range(1, 6)], [True, True, True, False, False])
        self.assertIn("2 earlier scheduled run(s)", out)
        self.assertEqual(self.tell(), "")

    def test_runs_that_never_started_are_found_out(self):
        self.schedule(changed_ago=timedelta(days=2, hours=2))
        out = self.tell()
        self.assertEqual(self.statuses(), ["missed"] * 3)
        self.assertIn("3 scheduled runs were missed", out)

    def test_one_that_can_still_start_is_not_missed(self):
        self.schedule(changed_ago=timedelta(hours=2), start_ago=timedelta(minutes=10))
        self.assertEqual(self.tell(), "")

    def test_nothing_is_missed_while_scheduling_is_off_or_before_it_was_turned_on(self):
        self.schedule(changed_ago=timedelta(days=3), enabled=False)
        self.assertEqual(self.tell(), "")
        self.schedule(changed_ago=timedelta(minutes=30))
        self.assertEqual(self.tell(), "")

    def test_only_what_came_after_the_last_recorded_run_is_missed(self):
        self.schedule(changed_ago=timedelta(days=5))
        planned = Schedule.from_row(get_schedule(self.conn)).due(self.now - timedelta(days=1))
        with self.conn:
            add_run(self.conn, planned, None, Outcome("done"))
        self.tell()
        self.assertEqual(self.statuses(), ["done", "missed"])

    def test_after_a_long_absence_only_the_latest_are_recorded(self):
        self.schedule(changed_ago=timedelta(days=200))
        self.tell()
        self.assertEqual(len(self.statuses()), schedule_news.MOST_MISSED)

    def test_a_missed_run_is_mentioned_until_the_user_was_asked_about_it(self):
        self.schedule(changed_ago=timedelta(hours=2))
        for _ in range(2):
            self.assertIn("was missed", self.tell())
            self.assertFalse(self.asked)
        self.assertIn("was missed", self.tell(offer=True, answer=False))
        self.assertEqual((self.asked, self.ran), (True, False))
        self.assertEqual(self.tell(offer=True), "")

    def test_a_missed_run_is_done_only_when_the_user_says_so(self):
        self.schedule(changed_ago=timedelta(hours=2))
        self.tell(offer=True, answer=True)
        self.assertTrue(self.ran)

    def test_ctrl_c_at_the_question_ends_imagent_and_it_is_asked_again(self):
        self.schedule(changed_ago=timedelta(hours=2))
        with self.assertRaises(SystemExit):
            self.tell(offer=True, answer=None)
        self.tell(offer=True)
        self.assertTrue(self.asked)

    def test_it_is_not_offered_while_indexing_runs(self):
        self.schedule(changed_ago=timedelta(hours=2))
        with single_instance("indexing", "Indexing"):
            self.assertIn("was missed", self.tell(offer=True))
        self.assertFalse(self.asked)

    def test_a_run_that_is_going_on_is_not_taken_for_a_crash(self):
        with self.conn:
            add_run(self.conn, self.now, self.now, Outcome("running"))
        with single_instance(scheduled.LOCK, "A scheduled run"):
            self.assertIn("going on now", self.tell())
        self.assertEqual(self.statuses(), ["running"])
        out = self.tell()
        self.assertIn(CRASHED_REASON, out)
        self.assertNotIn("indexed", out)  # nobody knows how many were
        self.assertEqual(self.statuses(), ["failed"])

    def test_a_damaged_database_is_left_to_the_command_to_report(self):
        self.conn.close()
        for path in self.home.glob("imagent.db*"):
            path.unlink()
        config.DB_PATH.write_bytes(b"this is not a database" * 100)
        self.assertEqual(self.tell(), "")


class WhenItIsToldTests(unittest.TestCase):
    def offers(self, *argv, tty=True, from_menu=False):
        out = io.StringIO()
        out.isatty = lambda: tty
        env = {menu.FROM_MENU_ENV: "1"} if from_menu else {}
        with mock.patch.object(schedule_news, "show") as show, mock.patch.object(menu, "needs_setup", return_value=False), \
                mock.patch.object(menu, "main"), mock.patch.object(failed, "main"), mock.patch.object(menu, "show_header"), \
                mock.patch("imagent.commands.help.main"), mock.patch("imagent.commands.uninstall.main"), \
                mock.patch.object(sys, "stdin", mock.Mock(**{"isatty.return_value": tty})), mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            cli.main(list(argv))
        return [call.args or tuple(call.kwargs.values()) for call in show.call_args_list]

    def test_a_missed_run_is_offered_only_when_the_menu_is_about_to_open(self):
        self.assertEqual(self.offers(), [(True,)])
        self.assertEqual(self.offers("failed"), [(False,)])

    def test_scripts_the_menus_commands_and_commands_that_need_nothing_do_not_tell(self):
        self.assertEqual(self.offers("failed", tty=False), [])
        self.assertEqual(self.offers("failed", from_menu=True), [])
        self.assertEqual(self.offers("help") + self.offers("uninstall"), [])


if __name__ == "__main__":
    unittest.main()
