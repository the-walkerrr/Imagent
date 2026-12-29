import contextlib
import errno
import io
import signal
import sqlite3
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import httpx

from imagent import cli, config
from imagent.commands import menu, scan, scheduled, setup
from imagent.db.connection import DatabaseProblem
from imagent.db.operations import add_run, get_or_add_root, set_device_settings, set_model_settings, set_schedule
from imagent.pipeline.schedule import Outcome
from imagent.vlm.analyzer import TIMEOUT, AnalysisFailed
from tests.support import DEVICE, SETTINGS, IsolatedHome, add_indexed


class CommandLineTests(unittest.TestCase):
    def test_it_is_not_listed_in_the_help(self):
        self.assertNotIn(cli.SCHEDULED_RUN, cli.build_parser().format_help())

    def test_it_never_starts_setup_and_tells_no_news(self):
        with mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main") as run_setup, \
                mock.patch.object(scheduled, "main") as run, mock.patch.object(cli, "_show_schedule_news") as news:
            cli.main(["scheduled-run"])
            cli.main(["scheduled-run", "--now"])
        self.assertEqual([call.kwargs for call in run.call_args_list], [{"now": False}, {"now": True}])
        run_setup.assert_not_called()
        news.assert_not_called()


class ScheduledRunTests(IsolatedHome):
    """The whole run, scan included, with the models replaced. Any question asked fails the test."""

    def setUp(self):
        super().setUp()
        self.out = io.StringIO()
        quiet = contextlib.redirect_stdout(self.out)
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.pictures = (self.work / "pictures").resolve()
        self.pictures.mkdir()
        self.seen = []       # the names of the images handed to the models, in order
        self.outcomes = {}   # name -> what indexing it does, one entry for each try: an exception is raised, a function is called
        asked = AssertionError("a question was asked")
        for target, name, replacement in (
            (scan, "check_ready", mock.Mock(return_value=(object(), SETTINGS))),
            (scan, "collect_versions", mock.Mock(return_value={})),
            (scan, "load_model", mock.Mock()),
            (scan, "unload_model", mock.Mock()),
            (scan, "index_image", mock.Mock(side_effect=self.index_image)),
            (scan.ocr, "check_available", mock.Mock()),
            (scan.questionary, "confirm", mock.Mock(side_effect=asked)),
            (scan.questionary, "select", mock.Mock(side_effect=asked)),
            (scan, "ask_for_folder", mock.Mock(side_effect=asked)),
            (sys, "stdin", mock.Mock(**{"isatty.return_value": True})),  # a real terminal, as in the window it runs in
        ):
            patcher = mock.patch.object(target, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("builtins.input", side_effect=asked)
        patcher.start()
        self.addCleanup(patcher.stop)

    def set_up_imagent(self, *folders):
        self.conn = self.connect()
        with self.conn:
            set_model_settings(self.conn, SETTINGS)
            set_device_settings(self.conn, DEVICE, "vd")
            for folder in folders:
                get_or_add_root(self.conn, str(folder))

    def index_image(self, conn, client, settings, root_id, path, on_stage, on_retry):
        self.seen.append(path.name)
        todo = self.outcomes.get(path.name)
        step = todo.pop(0) if todo else None
        if isinstance(step, BaseException):
            raise step
        if step is not None:
            step()
        add_indexed(conn, root_id, path)
        return "indexed", "A picture."

    def counts(self, outcome):
        return outcome.indexed, outcome.failed, outcome.waiting

    def test_everything_pending_is_indexed(self):
        self.set_up_imagent(self.pictures)
        for shade, name in enumerate(("a.png", "b.png")):
            self.make_image(self.pictures / name, shade)
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.reason, self.counts(outcome)), ("done", "", (2, 0, 0)))

    def test_with_nothing_new_the_models_are_not_even_loaded(self):
        self.set_up_imagent(self.pictures)
        self.assertEqual(scheduled.run().status, "done")
        scan.check_ready.assert_not_called()

    def test_without_setup_it_ends_and_leaves_nothing_behind(self):
        outcome = scheduled.run()
        self.assertEqual(outcome.status, "skipped")
        self.assertIn("not set up", outcome.reason)
        self.assertFalse(self.home.exists())

    def test_without_folders_it_ends(self):
        self.set_up_imagent()
        outcome = scheduled.run()
        self.assertEqual(outcome.status, "skipped")
        self.assertIn("No folders", outcome.reason)

    def test_folders_that_cannot_be_read_make_it_fail_only_when_there_is_no_other(self):
        away = self.work / "away"
        self.set_up_imagent(away)
        self.assertEqual(scheduled.run().status, "failed")
        with self.conn:
            get_or_add_root(self.conn, str(self.pictures))
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.unreadable_folders), ("done", 1))

    def test_it_is_skipped_while_indexing_runs_elsewhere(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        with scan.single_instance("indexing", "Indexing"):
            outcome = scheduled.run()
        self.assertEqual(outcome.status, "skipped")
        self.assertIn("already running", outcome.reason)
        self.assertEqual(self.seen, [])

    def test_it_is_skipped_when_indexing_starts_elsewhere_during_its_scan(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        with mock.patch.object(scheduled, "is_running", return_value=False), scan.single_instance("indexing", "Indexing"):
            outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.waiting), ("skipped", 1))

    def test_a_mass_deletion_is_kept_and_counted(self):
        self.set_up_imagent(self.pictures)
        image = self.make_image(self.pictures / "a.png")
        add_indexed(self.conn, 1, image)
        image.unlink()
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.kept), ("done", 1))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM image_data").fetchone()[0], 1)

    def test_lower_settings_are_not_offered(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        slow = [AnalysisFailed(TIMEOUT, "model_timeout", []) for _ in range(20)]
        self.outcomes["a.png"] = slow
        outcome = scheduled.run()
        self.assertEqual((outcome.status, self.counts(outcome)), ("done", (0, 1, 0)))
        self.assertIn("They stay queued", self.out.getvalue())

    def test_what_is_pending_afterwards_is_indexed_once_more_and_no_more(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.outcomes["a.png"] = [ValueError("bad"), ValueError("bad"), ValueError("bad")]
        outcome = scheduled.run()
        self.assertEqual(self.seen, ["a.png", "a.png"])
        self.assertEqual((outcome.status, self.counts(outcome)), ("done", (0, 1, 1)))

    def test_an_image_that_failed_first_and_was_indexed_then_is_not_a_failure(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.outcomes["a.png"] = [ValueError("bad")]
        self.assertEqual(self.counts(scheduled.run()), (1, 0, 0))

    def test_a_picture_added_meanwhile_is_indexed_too(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.outcomes["a.png"] = [lambda: self.make_image(self.pictures / "late.png", 9)]
        self.assertEqual(self.counts(scheduled.run()), (2, 0, 0))

    def time_is_up_when(self, condition):
        patcher = mock.patch.object(scan.Unattended, "time_is_up", lambda unattended: condition())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_it_stops_between_two_pictures_at_the_stop_time(self):
        self.set_up_imagent(self.pictures)
        for shade, name in enumerate(("a.png", "b.png", "c.png")):
            self.make_image(self.pictures / name, shade)
        self.time_is_up_when(lambda: len(self.seen) >= 2)
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.reason, self.counts(outcome)), ("stopped", scheduled.TIME_IS_UP, (2, 0, 1)))

    def test_it_is_done_when_the_last_picture_ends_after_the_stop_time(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.time_is_up_when(lambda: bool(self.seen))
        self.assertEqual(scheduled.run().status, "done")

    def test_a_stop_time_that_has_passed_scans_and_indexes_nothing(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        outcome = scheduled.run(datetime.now(timezone.utc) - timedelta(seconds=1))
        self.assertEqual((outcome.status, self.seen), ("stopped", []))
        scan.check_ready.assert_not_called()

    def test_a_stop_time_still_to_come_changes_nothing(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.assertEqual(scheduled.run(datetime.now(timezone.utc) + timedelta(hours=1)).status, "done")

    def test_ollama_failing_all_the_time_makes_it_fail_with_the_reason(self):
        self.set_up_imagent(self.pictures)
        for number in range(config.MAX_CONSECUTIVE_SERVICE_FAILURES + 1):
            self.make_image(self.pictures / f"{number}.png", number)
            self.outcomes[f"{number}.png"] = [httpx.ConnectError("refused")]
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.waiting), ("failed", config.MAX_CONSECUTIVE_SERVICE_FAILURES + 1))
        self.assertIn("Check that Ollama is running", outcome.reason)

    def test_a_check_that_stops_the_run_before_the_first_picture_is_the_reason(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        scan.check_ready.side_effect = scan.NotReady("Cannot reach Ollama.")
        outcome = scheduled.run()
        self.assertEqual((outcome.status, outcome.reason, outcome.waiting), ("failed", "Cannot reach Ollama.", 1))

    def test_ctrl_c_and_a_closed_window_are_not_failures(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        for error, reason in ((KeyboardInterrupt(), scheduled.INTERRUPTED), (SystemExit(128 + signal.SIGTERM), scheduled.CLOSED)):
            self.outcomes["a.png"] = [error]
            outcome = scheduled.run()
            self.assertEqual((outcome.status, outcome.reason, outcome.waiting), ("stopped", reason, 1))

    def test_a_closed_window_is_told_apart_from_an_error_of_the_disk(self):
        self.set_up_imagent(self.pictures)

        def closing():
            """What happens in a window that was closed: the signal ends the program, and the print on the way out fails."""
            def fail(*args, **kwargs):
                try:
                    raise SystemExit(128 + signal.SIGTERM)
                finally:
                    raise OSError(errno.EIO, "Input/output error")
            return fail
        with mock.patch.object(scan, "added_folders", side_effect=closing()):
            self.assertEqual((scheduled.run().status, scheduled.run().reason), ("stopped", scheduled.CLOSED))
        error = OSError(errno.EIO, "Input/output error")
        with mock.patch.object(scan, "added_folders", side_effect=error):
            self.assertEqual(scheduled.run().status, "failed")  # the output never was a terminal, so this is the disk
            with mock.patch.object(self.out, "isatty", side_effect=[True, False], create=True):  # the print failed before the signal came
                self.assertEqual(scheduled.run().reason, scheduled.CLOSED)

    def test_database_trouble_and_the_unforeseen_are_outcomes_too(self):
        self.set_up_imagent(self.pictures)
        for error, reason in ((DatabaseProblem("It is damaged."), "It is damaged."), (sqlite3.OperationalError("disk is full"), "disk is full"),
                              (ZeroDivisionError("oops"), "ZeroDivisionError")):
            with mock.patch.object(scan, "added_folders", side_effect=error):
                outcome = scheduled.run()
            self.assertEqual(outcome.status, "failed")
            self.assertIn(reason, outcome.reason)
        self.assertTrue((self.home / "last_error.log").exists())

    # The runs the schedule plans, and their record

    def plan(self, planned_ago=timedelta(0), length=timedelta(hours=8), enabled=True, changed_ago=timedelta(days=1)):
        """A schedule whose latest planned start was ``planned_ago`` before now (to the minute); returns that start."""
        planned = (datetime.now().astimezone() - planned_ago).replace(second=0, microsecond=0)
        with self.conn:
            set_schedule(self.conn, enabled, range(7), planned.strftime("%H:%M"), (planned + length).strftime("%H:%M"))
            self.conn.execute("UPDATE schedule SET changed_at = ?", ((datetime.now(timezone.utc) - changed_ago).isoformat(),))
        return planned.astimezone(timezone.utc)

    def rows(self):
        return [dict(row) for row in self.conn.execute("SELECT * FROM scheduled_runs ORDER BY run_id")]

    def due(self):
        return scheduled.run_due(datetime.now(timezone.utc))

    def test_a_planned_run_is_recorded_with_its_counts(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        planned = self.plan()
        during = []
        self.outcomes["a.png"] = [lambda: during.extend(self.rows())]
        self.assertEqual(self.due().status, "done")
        self.assertEqual([row["status"] for row in during], ["running"])  # a crash would leave this behind
        row, = self.rows()
        self.assertEqual((row["status"], row["indexed"], row["seen"], row["planned_at"]), ("done", 1, 0, planned.isoformat()))
        self.assertTrue(row["started_at"] <= row["ended_at"])

    def test_it_gets_the_stop_time_of_the_schedule(self):
        self.set_up_imagent(self.pictures)
        planned = self.plan(length=timedelta(hours=8))
        with mock.patch.object(scheduled, "run", return_value=Outcome("done")) as run:
            self.due()
        run.assert_called_once_with(planned + timedelta(hours=8))

    def test_a_planned_run_is_done_once(self):
        self.set_up_imagent(self.pictures)
        self.plan()
        self.due()
        with mock.patch.object(scheduled, "run") as run:
            self.assertEqual(self.due().status, "skipped")
        run.assert_not_called()
        self.assertEqual([row["status"] for row in self.rows()], ["done"])

    def test_one_that_starts_too_late_is_missed(self):
        self.set_up_imagent(self.pictures)
        self.plan(planned_ago=timedelta(minutes=17))
        with mock.patch.object(scheduled, "run") as run:
            self.assertEqual(self.due().status, "missed")
        run.assert_not_called()
        self.assertEqual([(row["status"], row["started_at"]) for row in self.rows()], [("missed", None)])

    def test_one_that_starts_a_little_late_is_done(self):
        self.set_up_imagent(self.pictures)
        self.plan(planned_ago=timedelta(minutes=13))
        self.assertEqual(self.due().status, "done")

    def test_nothing_is_done_or_recorded_when_scheduling_is_off_or_was_just_turned_on(self):
        self.set_up_imagent(self.pictures)
        with mock.patch.object(scheduled, "run") as run:
            self.assertEqual(self.due().status, "skipped")
            self.plan(enabled=False)
            self.assertEqual(self.due().status, "skipped")
            self.plan(planned_ago=timedelta(minutes=5), changed_ago=timedelta(0))
            self.assertEqual(self.due().status, "skipped")
        run.assert_not_called()
        self.assertEqual(self.rows(), [])

    def test_on_battery_it_is_skipped_and_the_reason_recorded(self):
        self.set_up_imagent(self.pictures)
        self.plan()
        with mock.patch.object(scheduled.power, "on_battery", return_value=True), mock.patch.object(scheduled, "run") as run:
            self.assertEqual(self.due().status, "skipped")
            run.assert_not_called()
            scheduled.run_now()  # the user is there and asked for it
            run.assert_called_once()
        self.assertEqual(self.rows()[0]["reason"], scheduled.ON_BATTERY)

    def test_the_computer_is_kept_awake_for_as_long_as_it_runs(self):
        self.set_up_imagent(self.pictures)
        self.plan()
        order = []

        @contextlib.contextmanager
        def keep_awake():
            order.append("awake")
            yield
            order.append("may sleep")
        with mock.patch.object(scheduled.power, "keep_awake", keep_awake), \
                mock.patch.object(scheduled, "run", side_effect=lambda stop: order.append("run") or Outcome("done")):
            self.due()
        self.assertEqual(order, ["awake", "run", "may sleep"])

    def test_one_planned_while_the_one_before_goes_on_is_skipped(self):
        self.set_up_imagent(self.pictures)
        self.plan()
        with scan.single_instance(scheduled.LOCK, "A scheduled run"):
            self.assertEqual(self.due().status, "skipped")
        self.assertEqual([(row["status"], row["reason"]) for row in self.rows()], [("skipped", scheduled.SECOND_RUN)])

    def test_one_that_crashed_is_recorded_as_failed_by_the_next(self):
        self.set_up_imagent(self.pictures)
        with self.conn:
            add_run(self.conn, datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc), Outcome("running"))
        self.plan()
        self.due()
        self.assertEqual([row["status"] for row in self.rows()], ["failed", "done"])

    def test_a_database_that_cannot_be_used_makes_it_fail_with_the_reason(self):
        self.home.mkdir(parents=True)
        config.DB_PATH.write_bytes(b"this is not a database" * 100)
        outcome = self.due()
        self.assertEqual(outcome.status, "failed")
        self.assertIn("damaged", outcome.reason)

    def test_main_says_how_it_ended_and_a_question_would_find_nobody(self):
        self.set_up_imagent(self.pictures)
        self.make_image(self.pictures / "a.png")
        self.plan()
        before, during = sys.stdin, []
        self.outcomes["a.png"] = [lambda: during.append((sys.stdin.isatty(), sys.stdin.read()))]
        with mock.patch.object(scheduled, "end_normally_when_killed"):  # it would stay in place for the other tests
            scheduled.main()
        self.assertEqual(during, [(False, "")])
        self.assertIs(sys.stdin, before)
        self.assertIn("Scheduled run done: 1 indexed, 0 failed, 0 still queued.", self.out.getvalue())

    def test_main_ends_with_an_error_code_only_when_the_run_failed(self):
        with mock.patch.object(scheduled, "end_normally_when_killed"):
            scheduled.main()  # not set up: skipped
            self.assertFalse(self.home.exists())
            self.set_up_imagent(self.work / "away")
            self.plan()
            with self.assertRaises(SystemExit) as stop:
                scheduled.main()
        self.assertEqual(stop.exception.code, 1)

    def test_a_run_the_user_asks_for_has_no_stop_time_and_is_not_news(self):
        self.set_up_imagent(self.pictures)
        with mock.patch.object(scheduled, "run", return_value=Outcome("done", indexed=3)) as run:
            scheduled.run_now()
        run.assert_called_once_with(None)
        row, = self.rows()
        self.assertEqual((row["planned_at"], row["status"], row["indexed"], row["seen"]), (None, "done", 3, 1))
        self.assertIn("3 indexed", self.out.getvalue())


if __name__ == "__main__":
    unittest.main()
