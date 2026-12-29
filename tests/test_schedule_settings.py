import contextlib
import io
import json
import os
import plistlib
import subprocess
import sys
import time as clock
import unittest
from datetime import datetime, time, timezone
from unittest import mock

from imagent import cli, config
from imagent.commands import schedule_settings, uninstall
from imagent.commands.menu import BACK
from imagent.db.operations import add_run, finish_run, get_or_add_root, get_schedule, set_schedule
from imagent.os_specific import power, scheduler
from imagent.pipeline.locking import single_instance
from imagent.pipeline.schedule import Outcome, Schedule
from tests.support import IsolatedHome

EVERY_DAY = frozenset(range(7))


class OnMacOS(IsolatedHome):
    """The scheduler as on macOS, on every computer the tests run on; ``launchctl`` and ``open`` are replaced (see IsolatedHome)."""

    def setUp(self):
        super().setUp()
        for target, name, value in ((scheduler, "supported", lambda: True), (scheduler, "_domain", lambda: "gui/501")):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.home.mkdir(parents=True)

    def commands(self):
        return [call.args for call in scheduler._run.call_args_list]

    def answer(self, code, message=""):
        scheduler._run.return_value = subprocess.CompletedProcess((), code, "", message)


class SchedulerTests(OnMacOS):
    def test_the_job_opens_the_script_in_terminal_on_the_chosen_days(self):
        scheduler.install(self.home, frozenset((0, 5, 6)), 23, 30)
        job = plistlib.loads(scheduler._job_file().read_bytes())
        script = self.home / "imagent-scheduled-run.command"
        self.assertEqual(job["ProgramArguments"], ["/usr/bin/open", "-g", "-a", "Terminal", str(script)])
        self.assertEqual(job["StartCalendarInterval"], [{"Weekday": day, "Hour": 23, "Minute": 30} for day in (1, 6, 0)])  # launchd: 0 is Sunday
        self.assertEqual(self.commands(), [("/bin/launchctl", "bootstrap", "gui/501", str(scheduler._job_file()))])
        self.assertTrue(scheduler.is_installed())
        if os.name == "posix":
            self.assertTrue(os.access(script, os.X_OK))

    @unittest.skipUnless(os.name == "posix", "a shell script")
    def test_the_window_closes_itself_after_a_run_that_went_well_and_stays_after_one_that_failed(self):
        """Closing is by the window's id, found while the script is busy: ended windows can have the same terminal device."""
        python, osascript, closed = self.work / "python", self.work / "osascript", self.work / "closed"
        osascript.write_text(f'#!/bin/sh\n[ "$1" = - ] && {{ cat >{self.work}/lookup; echo 42; }} || echo "$2" >>{closed}\n')
        osascript.chmod(0o700)
        for code, expected in ((1, ""), (0, 'tell application "Terminal" to close window id 42 saving no\n')):
            python.write_text(f'#!/bin/sh\n[ "$2" = -c ] && exit 0\nexit {code}\n')
            python.chmod(0o700)
            with mock.patch.object(sys, "executable", str(python)):
                scheduler.install(self.home, EVERY_DAY, 23, 0)
            script = self.home / "imagent-scheduled-run.command"
            script.write_text(script.read_text().replace("/usr/bin/osascript", str(osascript)).replace("sleep 1; exec", "exec"))
            self.assertEqual(subprocess.run([str(script)], timeout=20).returncode, code)
            end = clock.monotonic() + (5 if expected else 0.3)
            while not closed.exists() and clock.monotonic() < end:
                clock.sleep(0.05)
            clock.sleep(0.05)
            self.assertEqual(closed.read_text() if closed.exists() else "", expected)
        self.assertIn("busy of tab 1 of oneWindow", (self.work / "lookup").read_text())

    def test_installing_again_replaces_the_job(self):
        scheduler.install(self.home, EVERY_DAY, 23, 0)
        scheduler.install(self.home, EVERY_DAY, 1, 0)
        self.assertEqual([command[1] for command in self.commands()], ["bootstrap", "bootout", "bootstrap"])
        self.assertEqual(plistlib.loads(scheduler._job_file().read_bytes())["StartCalendarInterval"][0]["Hour"], 1)

    def test_a_refused_job_leaves_nothing_behind(self):
        self.answer(5, "Bootstrap failed: 5: Input/output error")
        with self.assertRaisesRegex(scheduler.SchedulerError, "Bootstrap failed"):
            scheduler.install(self.home, EVERY_DAY, 23, 0)
        self.assertFalse(scheduler.is_installed())

    def test_removing_says_whether_there_was_one_and_does_not_mind_one_that_is_not_loaded(self):
        self.assertFalse(scheduler.remove())
        scheduler.install(self.home, EVERY_DAY, 23, 0)
        self.answer(3, "No such process")
        self.assertTrue(scheduler.remove())
        self.assertFalse(scheduler.is_installed())

    @unittest.skipUnless(os.name == "posix", "a shell script")
    def test_the_script_runs_imagent_and_passes_on_the_arguments(self):
        python = self.work / "a python's folder" / "python"  # a path the shell must not take apart
        python.parent.mkdir()
        python.write_text('#!/bin/sh\necho "$@"\n')
        python.chmod(0o700)
        with mock.patch.object(sys, "executable", str(python)):
            scheduler.open_window(self.home, "check-folders", ("--check-folders",), close_window=False)
        out = subprocess.run([str(self.home / "imagent-check-folders.command")], capture_output=True, text=True)
        self.assertEqual(out.stdout.splitlines()[-1], "-P -m imagent scheduled-run --check-folders")

    @unittest.skipUnless(os.name == "posix", "a shell script")
    def test_the_script_removes_the_job_and_itself_when_imagent_is_gone(self):
        with mock.patch.object(sys, "executable", str(self.work / "no python here")):
            scheduler.install(self.home, EVERY_DAY, 23, 0)
        script = self.home / "imagent-scheduled-run.command"
        text = script.read_text().replace("/bin/launchctl", "echo launchctl")  # not the real one
        script.write_text(text)
        out = subprocess.run([str(script)], capture_output=True, text=True)
        self.assertIn("not on this computer any more", out.stdout)
        self.assertIn(f"launchctl bootout gui/{os.getuid()}/{scheduler.LABEL}", out.stdout)
        self.assertFalse(scheduler.is_installed() or script.exists())


class PowerTests(unittest.TestCase):
    CUSTOM = "Battery Power:\n displaysleep         2\n sleep                1\nAC Power:\n displaysleep         10\n sleep                {}\n disksleep            10\n"

    def asked(self, answer):
        return mock.patch.object(power, "_pmset", return_value=answer)

    def test_the_battery(self):
        for text, expected in (("Now drawing from 'Battery Power'\n -InternalBattery-0", True), ("Now drawing from 'AC Power'\n", False), ("", False)):
            with self.asked(text):
                self.assertEqual(power.on_battery(), expected)

    def test_sleep_is_read_for_the_time_it_is_plugged_in(self):
        for text, expected in ((self.CUSTOM.format(0), False), (self.CUSTOM.format(1), True), ("AC Power:\n sleep 0\n", False), ("", None)):
            with self.asked(text):
                self.assertEqual(power.sleeps_when_plugged_in(), expected)

    def test_a_laptop_and_a_desktop_have_the_setting_in_different_places(self):
        with self.asked("-InternalBattery-0"):
            self.assertIn("Battery > Options", power.how_to_stay_awake())
        with self.asked(""):
            self.assertIn("> Energy >", power.how_to_stay_awake())

    @unittest.skipUnless(sys.platform == "darwin", "caffeinate is a part of macOS")
    def test_it_is_kept_awake_only_while_the_block_runs(self):
        real = subprocess.Popen
        started = []
        with mock.patch.object(power.subprocess, "Popen", side_effect=lambda *a, **k: started.append(real(*a, **k)) or started[-1]):
            with power.keep_awake():
                self.assertIsNone(started[0].poll())
        self.assertIsNotNone(started[0].poll())


class LabelTests(unittest.TestCase):
    def test_the_schedule_in_a_few_words(self):
        def label(days, enabled=True):
            return schedule_settings.label(Schedule(enabled, frozenset(days), time(23), time(7), datetime.now(timezone.utc)))
        self.assertEqual(label(range(7)), "Every day, 23:00 to 07:00")
        self.assertEqual(label(range(5)), "Monday to Friday, 23:00 to 07:00")
        self.assertEqual(label((0, 2)), "Mon, Wed, 23:00 to 07:00")
        self.assertEqual((label(range(7), enabled=False), schedule_settings.label(None)), ("Off", "Off"))


class MenuTests(OnMacOS):
    """The menu driven with the answers given in turn, ending with Back."""

    def setUp(self):
        super().setUp()
        self.conn = self.connect()

    def run_menu(self, *answers, refused=([],)):
        """``refused``: what each folder check answers in turn. Returns everything that was said."""
        given, self.asked, out = iter([*answers, BACK]), [], io.StringIO()

        def select(question, entries, default=None, note=None):
            self.asked.append((question, [entry.value for entry in entries], default))
            return next(given)
        with mock.patch.object(schedule_settings, "select", side_effect=select), \
                mock.patch.object(schedule_settings, "done", side_effect=lambda text: out.write(text + "\n")), \
                mock.patch.object(schedule_settings.questionary, "print", side_effect=lambda text="", **kw: out.write(text + "\n")), \
                mock.patch.object(schedule_settings, "_check_in_window", side_effect=list(refused)) as self.checks, \
                mock.patch.object(schedule_settings.subprocess, "run") as self.opened:
            schedule_settings.main()
        self.assertEqual(list(given), [])
        return out.getvalue()

    def turned_on(self):
        with self.conn:
            set_schedule(self.conn, True, range(7), "23:00", "07:00")

    def stored(self):
        row = get_schedule(self.conn)
        return row and (row["enabled"], row["days"], row["start_time"], row["stop_time"])

    def add_folder(self):
        with self.conn:
            get_or_add_root(self.conn, str(self.work))

    def test_turning_it_on_sets_the_job_and_the_schedule(self):
        out = self.run_menu(schedule_settings.TURN_ON, frozenset(range(5)), "22:00", "06:00")
        self.assertEqual(self.stored(), (1, "01234", "22:00", "06:00"))
        self.assertTrue(scheduler.is_installed())
        self.assertIn("Monday to Friday, 22:00 to 06:00", out)
        self.assertIn("plugged in", out)
        self.assertEqual([default for _, _, default in self.asked[1:4]], [EVERY_DAY, "23:00", "07:00"])

    def test_the_sleep_warning_is_only_for_a_computer_that_would_sleep(self):
        for sleeps, told in ((True, True), (False, False), (None, False)):
            with mock.patch.object(power, "sleeps_when_plugged_in", return_value=sleeps):
                out = self.run_menu(schedule_settings.TURN_ON, EVERY_DAY, "23:00", "07:00")
            self.assertEqual("goes to sleep by itself" in out, told, sleeps)
            self.run_menu(schedule_settings.TURN_OFF)

    def test_back_at_any_question_changes_nothing(self):
        for answers in ((BACK,), (EVERY_DAY, BACK), (EVERY_DAY, "23:00", BACK)):
            self.run_menu(schedule_settings.TURN_ON, *answers)
        self.assertIsNone(self.stored())
        self.assertFalse(scheduler.is_installed())

    def test_the_stop_times_follow_the_start_and_leave_it_out(self):
        self.run_menu(schedule_settings.TURN_ON, EVERY_DAY, "22:00", "06:00")
        stops = self.asked[3][1]
        self.assertEqual((stops[:3], stops[-2:], len(stops)), (["23:00", "00:00", "01:00"], ["21:00", BACK], 24))

    def test_a_scheduler_that_refuses_is_told_and_it_stays_off(self):
        self.answer(5, "Bootstrap failed")
        out = self.run_menu(schedule_settings.TURN_ON, EVERY_DAY, "23:00", "07:00")
        self.assertIn("could not be turned on", out)
        self.assertEqual(self.stored()[0], 0)

    def test_the_days_and_hours_can_be_changed_and_the_job_follows(self):
        self.turned_on()
        self.run_menu(schedule_settings.DAYS, frozenset((5, 6)), schedule_settings.HOURS, "01:00", "05:00")
        self.assertEqual(self.stored(), (1, "56", "01:00", "05:00"))
        times = plistlib.loads(scheduler._job_file().read_bytes())["StartCalendarInterval"]
        self.assertEqual(times, [{"Weekday": 6, "Hour": 1, "Minute": 0}, {"Weekday": 0, "Hour": 1, "Minute": 0}])

    def test_single_days_can_be_picked(self):
        self.turned_on()
        with mock.patch.object(schedule_settings.questionary, "checkbox") as checkbox:
            checkbox.return_value.ask.side_effect = [[1, 3], None]
            self.run_menu(schedule_settings.DAYS, "choose", schedule_settings.DAYS, "choose")
        self.assertEqual(self.stored()[1], "13")  # the second time ended with Ctrl+C: nothing changed

    def test_turning_it_off_removes_the_job_and_keeps_the_choices(self):
        self.run_menu(schedule_settings.TURN_ON, frozenset(range(5)), "22:00", "06:00")
        self.run_menu(schedule_settings.TURN_OFF)
        self.assertFalse(scheduler.is_installed())
        self.assertEqual(self.stored(), (0, "01234", "22:00", "06:00"))
        self.run_menu(schedule_settings.TURN_ON, BACK)
        self.assertEqual(self.asked[1][2], frozenset(range(5)))

    def test_run_now_opens_a_window_unless_indexing_runs(self):
        self.turned_on()
        with single_instance("indexing", "Indexing"):
            self.assertIn("already running", self.run_menu(schedule_settings.RUN_NOW))
        self.assertEqual(self.commands(), [])
        self.run_menu(schedule_settings.RUN_NOW)
        self.assertEqual(self.commands(), [("/usr/bin/open", "-a", "Terminal", str(self.home / "imagent-run-now.command"))])
        self.assertIn("scheduled-run --now", (self.home / "imagent-run-now.command").read_text())

    def test_past_runs_are_listed_the_latest_first(self):
        self.assertNotIn(schedule_settings.PAST_RUNS, [v for _, values, _ in (self.run_menu(), self.asked)[1] for v in values])
        with self.conn:
            for day, status in ((1, "done"), (2, "stopped")):
                at = datetime(2026, 12, day, 12, tzinfo=timezone.utc)
                finish_run(self.conn, add_run(self.conn, at, at, Outcome("running")), Outcome(status, "Why.", indexed=day))
        out = self.run_menu(schedule_settings.PAST_RUNS)
        self.assertLess(out.index("stopped: 2 indexed"), out.index("done: 1 indexed"))

    def test_turning_it_on_checks_the_folders_until_they_can_be_read(self):
        self.add_folder()
        out = self.run_menu(schedule_settings.TURN_ON, EVERY_DAY, "23:00", "07:00", "open", "again", refused=(["/Users/me/Documents"], []))
        self.assertIn("/Users/me/Documents", out)
        self.assertIn("may read your folders.", out)
        self.assertEqual((self.checks.call_count, self.opened.call_count), (2, 1))

    def test_the_folders_can_be_left_as_they_are(self):
        self.add_folder()
        self.run_menu(schedule_settings.TURN_ON, EVERY_DAY, "23:00", "07:00", "leave", refused=(["/x"],))
        self.assertEqual((self.checks.call_count, self.stored()[0]), (1, 1))

    def test_a_check_without_an_answer_or_a_window_is_told(self):
        self.add_folder()
        self.turned_on()
        self.assertIn("did not finish", self.run_menu(schedule_settings.CHECK, refused=(None,)))
        self.assertIn("could not be done", self.run_menu(schedule_settings.CHECK, refused=(scheduler.SchedulerError("No."),)))

    def test_a_new_folder_is_only_checked_while_scheduling_is_on(self):
        with mock.patch.object(schedule_settings, "check_folders") as check:
            schedule_settings.check_new_folder()
            check.assert_not_called()
            self.turned_on()
            schedule_settings.check_new_folder()
        check.assert_called_once_with()


class FolderCheckTests(OnMacOS):
    def test_the_window_reads_the_folders_and_leaves_the_answer(self):
        conn = self.connect()
        with conn:
            get_or_add_root(conn, str(self.work))
        with mock.patch.object(schedule_settings, "unreadable", return_value=["/x"]) as unreadable, contextlib.redirect_stdout(io.StringIO()):
            cli.main(["scheduled-run", "--check-folders"])
        unreadable.assert_called_once_with([str(self.work)])
        self.assertEqual(json.loads((self.home / schedule_settings.CHECK_RESULT).read_text()), ["/x"])

    def test_the_answer_is_waited_for_and_an_old_one_is_not_taken_for_it(self):
        result = self.home / schedule_settings.CHECK_RESULT
        result.write_text('["old"]')
        with mock.patch.object(schedule_settings.time, "sleep", side_effect=lambda seconds: result.write_text('["new"]')):
            self.assertEqual(schedule_settings._check_in_window(), ["new"])
        self.assertFalse(result.exists())

    def test_it_does_not_wait_for_ever(self):
        with mock.patch.object(schedule_settings, "CHECK_SECONDS", 0):
            self.assertIsNone(schedule_settings._check_in_window())

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "permissions that keep this user out")
    def test_what_may_not_be_read_is_found_one_level_down_too(self):
        locked, inside = self.work / "locked", self.work / "open" / "inside"
        for folder in (locked, inside, self.work / "open" / ".hidden"):
            folder.mkdir(parents=True)
            self.addCleanup(folder.chmod, 0o700)
            folder.chmod(0)
        found = schedule_settings.unreadable([str(locked), str(self.work / "open"), str(self.work / "gone")])
        self.assertEqual(found, [str(locked), str(inside)])


class UninstallTests(OnMacOS):
    def test_the_job_is_removed_first(self):
        scheduler.install(self.home, EVERY_DAY, 23, 0)
        order = []
        with mock.patch.object(uninstall, "_remove_tree", side_effect=lambda path: order.append(scheduler.is_installed()) or True), \
                mock.patch.object(config, "IMAGENT_HOME", self.home / ".imagent"), contextlib.redirect_stdout(io.StringIO()) as out:
            problems = uninstall.delete_everything({"models": [], "data_dir": self.home}, None)
        self.assertEqual((problems, order), ([], [False]))
        self.assertIn("Turned off scheduled indexing", out.getvalue())

    def test_a_job_that_cannot_be_removed_is_a_problem_to_tell(self):
        with mock.patch.object(scheduler, "remove", side_effect=scheduler.SchedulerError("No.")):
            self.assertIn("No.", uninstall.remove_job()[0])


if __name__ == "__main__":
    unittest.main()
