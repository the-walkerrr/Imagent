import contextlib
import io
import os
import re
import sqlite3
import subprocess
import sys
import unittest
from unittest import mock

import questionary

from imagent import cli, config
from imagent.commands import delete, failed, forget, menu, scan, search, settings, setup, uninstall
from imagent.commands import help as help_command
from imagent.db.connection import DatabaseProblem
from imagent.pipeline.console import run_cli
from imagent.db.operations import get_or_add_root, mark_root_scanned, set_device_settings, set_model_settings, upsert_backlog
from tests.support import DEVICE, SETTINGS, IsolatedHome, add_indexed


class RunCliTests(IsolatedHome):
    def _ends_with(self, error: BaseException) -> SystemExit:
        def main():
            raise error
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                run_cli(main, cancelled="Search cancelled.")
        return stop.exception

    def test_ctrl_c(self):
        self.assertIn("Search cancelled.", str(self._ends_with(KeyboardInterrupt()).code))

    def test_a_question_with_no_terminal_to_answer_it(self):
        self.assertIn("no terminal", str(self._ends_with(EOFError()).code))

    def test_database_problems_are_shown_as_their_message(self):
        self.assertIn("is damaged", str(self._ends_with(DatabaseProblem("The Imagent database is damaged.")).code))

    def test_a_terminal_that_was_closed_is_not_reported_as_an_unexpected_error(self):
        with mock.patch("imagent.pipeline.console._terminal_is_there", return_value=False):
            message = str(self._ends_with(OSError(5, "Input/output error")).code)
        self.assertIn("terminal is not there any more", message)
        self.assertFalse((self.home / "last_error.log").exists())

    def test_the_same_error_on_a_terminal_that_is_there_is_still_reported_as_unexpected(self):
        with mock.patch("imagent.pipeline.console._terminal_is_there", return_value=True):
            message = str(self._ends_with(OSError(5, "Input/output error")).code)
        self.assertIn("Something unexpected went wrong", message)
        self.assertTrue((self.home / "last_error.log").exists())

    def test_a_database_error_in_the_middle_of_work_is_explained(self):
        self.assertIn("disk is full", str(self._ends_with(sqlite3.OperationalError("database or disk is full")).code))

    def test_the_unexpected_ends_politely_and_keeps_the_details(self):
        try:
            raise ZeroDivisionError("oops")
        except ZeroDivisionError as exc:
            message = str(self._ends_with(exc).code)
        self.assertIn("Something unexpected went wrong", message)
        self.assertIn("last_error.log", message)
        self.assertIn("ZeroDivisionError", (self.home / "last_error.log").read_text())
        self.assertNotIn("Traceback", message)

    def test_a_clean_exit_passes_through(self):
        with self.assertRaises(SystemExit) as stop:
            run_cli(lambda: (_ for _ in ()).throw(SystemExit(0)))
        self.assertEqual(stop.exception.code, 0)


class ExitGapTests(unittest.TestCase):
    """On a terminal, every way the program ends leaves a blank line before the shell's prompt, once."""

    def end(self, run, tty=True):
        out, err = io.StringIO(), io.StringIO()
        out.isatty = lambda: tty
        code = None
        with mock.patch.object(cli, "_run", side_effect=run), mock.patch("imagent.pipeline.console.gap_shown", False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main([])
            except SystemExit as stop:
                code = stop.code
        return out.getvalue(), err.getvalue(), code

    def test_a_normal_end(self):
        self.assertEqual(self.end(lambda argv: None)[0], "\n")

    def test_a_message_is_shown_before_the_gap(self):
        out, err, code = self.end(lambda argv: sys.exit("Nothing to do."))
        self.assertEqual((out, err, code), ("\n", "Nothing to do.\n", 1))

    def test_an_exit_code_is_kept(self):
        self.assertEqual(self.end(lambda argv: sys.exit(2)), ("\n", "", 2))

    def test_no_gap_when_output_is_redirected(self):
        self.assertEqual(self.end(lambda argv: sys.exit("Nothing to do."), tty=False), ("", "", "Nothing to do."))


class HeaderTests(IsolatedHome):
    """The IMAGENT banner starts every command typed in a terminal, once."""

    def run_command(self, *argv, tty=True, from_menu=False):
        out = io.StringIO()
        out.isatty = lambda: tty
        with mock.patch.object(menu, "needs_setup", return_value=False), mock.patch.object(failed, "main"), mock.patch.object(menu, "main") as run_menu, \
                mock.patch.dict(os.environ), mock.patch.object(menu.questionary, "print", side_effect=lambda text="", **kw: out.write(text + "\n")), \
                mock.patch("imagent.pipeline.console.gap_shown", True), contextlib.redirect_stdout(out):
            os.environ.pop(menu.FROM_MENU_ENV, None)
            if from_menu:
                os.environ[menu.FROM_MENU_ENV] = "1"
            cli.main(list(argv))
        return out.getvalue(), run_menu

    def test_a_command_starts_with_the_banner(self):
        out, _ = self.run_command("failed")
        self.assertIn(menu.LOGO, out)
        self.assertIn(menu.TAGLINE, out)

    def test_every_command_shows_it(self):
        for command in ("failed", "help", "settings", "forget"):
            with mock.patch.object(cli, "run_cli"):
                out, _ = self.run_command(command)
            self.assertIn(menu.LOGO, out, command)

    def test_it_is_not_shown_when_the_output_is_not_a_terminal(self):
        out, _ = self.run_command("failed", tty=False)
        self.assertNotIn(menu.LOGO, out)

    def test_a_command_the_menu_started_does_not_repeat_it(self):
        out, _ = self.run_command("failed", from_menu=True)
        self.assertNotIn(menu.LOGO, out)

    def test_the_menu_run_with_no_command_starts_with_it_too(self):
        out, run_menu = self.run_command()
        self.assertEqual(out.count(menu.LOGO), 1)
        run_menu.assert_called_once_with()

    def test_the_menu_opening_later_in_the_run_does_not_print_it_again(self):
        """After setup, or at the end of a scan, the menu opens in the same run: only cli.py prints the banner."""
        out = io.StringIO()
        with mock.patch.object(menu.questionary, "select") as select, mock.patch.object(menu, "failed_count", return_value=0), \
                mock.patch.object(menu.questionary, "print", side_effect=lambda text="", **kw: out.write(text + "\n")):
            select.return_value.ask.return_value = menu.EXIT
            menu.main()
        self.assertNotIn(menu.LOGO, out.getvalue())

    def test_the_menu_opened_by_a_command_the_menu_started_does_not_show_it(self):
        out = io.StringIO()
        with mock.patch.object(menu.questionary, "print", side_effect=lambda text="", **kw: out.write(text + "\n")), \
                mock.patch.dict(os.environ, {menu.FROM_MENU_ENV: "1"}):
            menu.show_header()
        self.assertEqual(out.getvalue(), "")

    def test_the_menu_starts_its_command_with_the_marker(self):
        with mock.patch.object(menu.questionary, "select") as select, mock.patch.object(menu, "failed_count", return_value=0), \
                mock.patch.object(menu.subprocess, "Popen") as popen, mock.patch.object(menu.questionary, "print"):
            select.return_value.ask.return_value = menu.SCAN[1]
            popen.return_value.wait.return_value = 0
            with self.assertRaises(SystemExit):
                menu.main()
        self.assertEqual(popen.call_args.kwargs["env"][menu.FROM_MENU_ENV], "1")


class CommandLineTests(IsolatedHome):
    def run_command(self, *argv, needs_setup=False):
        with mock.patch.object(menu, "needs_setup", return_value=needs_setup), mock.patch.object(search, "main") as run_search, mock.patch.object(scan, "main") as run_scan, mock.patch.object(scan, "add") as run_scan_add, \
                mock.patch.object(failed, "main") as run_failed, mock.patch.object(menu, "main") as run_menu, \
                mock.patch.object(setup, "main") as run_setup, mock.patch.object(uninstall, "main") as run_uninstall, \
                mock.patch.object(settings, "main") as run_settings, mock.patch.object(delete, "main") as run_delete, mock.patch("imagent.pipeline.folder_picker.start_listing"):
            cli.main(list(argv))
        return {"search": run_search, "scan": run_scan, "add": run_scan_add, "failed": run_failed, "menu": run_menu, "setup": run_setup,
                "uninstall": run_uninstall, "delete": run_delete, "settings": run_settings}

    def test_search_gets_the_words_typed_as_one_query(self):
        runs = self.run_command("search", "red", "car", "at", "night")
        runs["search"].assert_called_once_with("red car at night", full=None)
        self.assertEqual([name for name, run in runs.items() if run.called], ["search"])

    def test_search_short_is_passed_on(self):
        self.run_command("search", "--short", "red", "car")["search"].assert_called_once_with("red car", full=False)

    def test_search_full_and_short_cannot_be_given_together(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            self.run_command("search", "--full", "--short", "red car")
        self.assertEqual(stop.exception.code, 2)

    def test_search_full_is_passed_on(self):
        self.run_command("search", "--full", "red", "car")["search"].assert_called_once_with("red car", full=True)

    def test_search_full_can_come_after_the_query(self):
        self.run_command("search", "bike in a cloudy weather", "--full")["search"].assert_called_once_with("bike in a cloudy weather", full=True)
        self.run_command("search", "bike", "in", "cloudy", "--full")["search"].assert_called_once_with("bike in cloudy", full=True)

    def test_search_with_no_words_gets_an_empty_query(self):
        self.run_command("search")["search"].assert_called_once_with("", full=None)

    def test_scan_takes_no_arguments(self):
        runs = self.run_command("scan")
        runs["scan"].assert_called_once_with()
        self.assertEqual([name for name, run in runs.items() if run.called], ["scan"])

    def test_add_gets_the_folder(self):
        runs = self.run_command("add", "/pictures")
        runs["add"].assert_called_once_with("/pictures")
        self.assertEqual([name for name, run in runs.items() if run.called], ["add"])

    def test_add_without_a_folder_starts_listing_the_folders_before_setup(self):
        from imagent.pipeline import folder_picker
        order = []
        with mock.patch.object(folder_picker, "start_listing", side_effect=lambda: order.append("list")) as listing, \
                mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main", side_effect=lambda: order.append("setup")), \
                mock.patch.object(scan, "add"), mock.patch.object(sys.stdin, "isatty", return_value=True), contextlib.redirect_stdout(io.StringIO()):
            cli.main(["add"])
        listing.assert_called_once_with()
        self.assertEqual(order, ["list", "setup"])

    def test_the_folders_are_not_listed_when_a_folder_is_given_or_there_is_no_terminal(self):
        from imagent.pipeline import folder_picker
        for argv, tty in ((["add", "/pictures"], True), (["add"], False), (["scan"], True), (["search", "cat"], True)):
            with mock.patch.object(folder_picker, "start_listing") as listing, mock.patch.object(menu, "needs_setup", return_value=False), \
                    mock.patch.object(scan, "add"), mock.patch.object(scan, "main"), mock.patch.object(search, "main"), \
                    mock.patch.object(sys.stdin, "isatty", return_value=tty):
                cli.main(argv)
            listing.assert_not_called()

    def test_add_without_a_folder_asks_for_one_itself(self):
        runs = self.run_command("add")
        runs["add"].assert_called_once_with(None)

    def test_delete_gets_every_folder_given(self):
        runs = self.run_command("delete", "/pictures", "/my photos")
        runs["delete"].assert_called_once_with(["/pictures", "/my photos"])
        self.assertEqual([name for name, run in runs.items() if run.called], ["delete"])

    def test_delete_without_a_folder_chooses_from_the_added_ones(self):
        self.run_command("delete")["delete"].assert_called_once_with([])

    def test_scan_with_a_folder_is_gone(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            self.run_command("scan", "/pictures")
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("unrecognized arguments", err.getvalue())

    def test_scan_add_is_gone(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            self.run_command("scan", "add", "/pictures")
        self.assertEqual(stop.exception.code, 2)

    def test_failed_takes_no_arguments(self):
        runs = self.run_command("failed")
        runs["failed"].assert_called_once_with()
        self.assertEqual([name for name, run in runs.items() if run.called], ["failed"])

    def test_setup_and_uninstall_take_no_arguments(self):
        for command in ("setup", "uninstall"):
            runs = self.run_command(command)
            runs[command].assert_called_once_with()
            self.assertEqual(sorted(name for name, run in runs.items() if run.called),
                             sorted([command, "menu"] if command == "setup" else [command]))  # setup opens the menu once it is done

    def test_help_runs_without_setup_and_takes_no_arguments(self):
        with mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main") as run_setup, \
                mock.patch.object(help_command, "main") as run_help:
            cli.main(["help"])
        run_help.assert_called_once_with()
        run_setup.assert_not_called()

    def test_help_explains_every_command(self):
        commands = set(cli.build_parser()._subparsers._group_actions[0].choices) - cli.HIDDEN_COMMANDS
        self.assertEqual({name for name, _, _ in help_command.COMMANDS}, commands)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            help_command.main()
        for command in commands:
            self.assertIn(f"imagent {command}", out.getvalue())

    def test_help_is_styled_only_on_a_terminal_and_says_the_same_either_way(self):
        with mock.patch.object(sys.stdout, "isatty", return_value=False):  # whatever the tests run in
            plain = help_command.render()
        self.assertNotIn("\033[", plain)
        with mock.patch.object(sys.stdout, "isatty", return_value=True), mock.patch.dict(os.environ, {"TERM": "xterm"}):
            os.environ.pop("NO_COLOR", None)
            styled = help_command.render()
            os.environ["NO_COLOR"] = "1"
            with mock.patch.object(sys.stdout, "isatty", return_value=False):
                self.assertEqual(help_command.render(), plain)
        self.assertIn("\033[", styled)
        self.assertEqual(re.sub(r"\033\[[0-9;]*m", "", styled), plain)
        self.assertIn(f"\033[{help_command.BOLD}mimagent search \"red car at night\" --full\033[0m", styled)

    def test_help_table_fits_a_narrow_terminal_and_keeps_the_descriptions_in_the_right_column(self):
        right = " " * help_command.RIGHT
        for columns in (60, 80, 200):
            with mock.patch.object(help_command.shutil, "get_terminal_size", return_value=os.terminal_size((columns, 24))), \
                    mock.patch.object(sys.stdout, "isatty", return_value=False):  # unstyled: colour codes would count as width
                table = [line for line in help_command.render().splitlines() if line.startswith(" ")]
            self.assertLessEqual(max(len(line) for line in table), min(columns - 1, help_command.WIDTH), columns)
            for line in table:  # a row of a table starts with a name, every other line of it sits in the right column
                self.assertTrue(line.startswith(right) or line[2] != " ", (columns, line))
            self.assertGreater(sum(line.startswith(right) for line in table), len(help_command.COMMANDS))

    def test_every_command_the_menu_offers_exists(self):
        for command in (menu.SEARCH[1], menu.SCAN[1], menu.FAILED_COMMAND, menu.SETTINGS[1], menu.HELP[1]):
            self.assertEqual(cli.build_parser().parse_args([command]).command, command)
        added = cli.build_parser().parse_args([*menu.ADD_FOLDER[1].split(), "/pictures"])
        self.assertEqual((added.command, added.folder), ("add", "/pictures"))

    def test_no_command_opens_the_menu(self):
        runs = self.run_command()
        runs["menu"].assert_called_once_with()
        self.assertEqual([name for name, run in runs.items() if run.called], ["menu"])

    def test_the_menu_opens_only_after_setup_when_it_has_not_been_done(self):
        with mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main") as run_setup, \
                mock.patch.object(menu, "main") as run_menu, contextlib.redirect_stdout(io.StringIO()):
            order = []
            run_setup.side_effect = lambda: order.append("setup")
            run_menu.side_effect = lambda: order.append("menu")
            cli.main([])
        self.assertEqual(order, ["setup", "menu"])

    def test_the_menu_does_not_open_when_setup_is_cancelled_or_fails(self):
        for error in (KeyboardInterrupt, SystemExit("Ollama is required.")):
            with mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main", side_effect=error), \
                    mock.patch.object(menu, "main") as run_menu, contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                cli.main([])
            run_menu.assert_not_called()

    def test_every_command_but_setup_and_uninstall_runs_setup_first_when_it_has_not_been_done(self):
        for argv in (["search", "red car"], ["scan"], ["add", "/pictures"], ["failed"], ["forget"]):
            with mock.patch.object(menu, "needs_setup", return_value=True), mock.patch.object(setup, "main") as run_setup, \
                    mock.patch.object(search, "main") as run_search, mock.patch.object(scan, "main") as run_scan, \
                    mock.patch.object(scan, "add") as run_scan_add, mock.patch.object(failed, "main") as run_failed, \
                    mock.patch.object(forget, "main") as run_forget, contextlib.redirect_stdout(io.StringIO()):
                order = []
                run_setup.side_effect = lambda: order.append("setup")
                for run in (run_search, run_scan, run_scan_add, run_failed, run_forget):
                    run.side_effect = lambda *a, **k: order.append("command")
                cli.main(argv)
            self.assertEqual(order, ["setup", "command"], argv)

    def test_settings_runs_setup_first_when_it_has_not_been_done(self):
        runs = self.run_command("settings", needs_setup=True)
        self.assertTrue(runs["setup"].called)
        self.assertTrue(runs["settings"].called)

    def test_setup_and_uninstall_do_not_run_setup_first(self):
        for command in ("setup", "uninstall"):
            runs = self.run_command(command, needs_setup=True)
            self.assertEqual(runs["setup"].call_count, command == "setup")

    def test_the_command_does_not_run_when_setup_is_cancelled_or_fails(self):
        for error in (KeyboardInterrupt, SystemExit("Ollama is required.")):
            with mock.patch.object(menu, "needs_setup", return_value=True), \
                    mock.patch.object(setup, "main", side_effect=error), mock.patch.object(scan, "add") as run_scan_add, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["add", "/pictures"])
            run_scan_add.assert_not_called()

    def test_a_command_that_does_not_exist_is_refused_and_nothing_runs(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            self.run_command("reembed")
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("invalid choice", err.getvalue())

    def test_a_command_ends_politely_when_it_is_cancelled(self):
        with mock.patch.object(menu, "needs_setup", return_value=False), mock.patch.object(search, "main", side_effect=KeyboardInterrupt), \
                mock.patch.object(sys.stdout, "isatty", return_value=False), self.assertRaises(SystemExit) as stop:  # on a terminal the message is printed instead
            cli.main(["search", "x"])
        self.assertIn("Search cancelled.", str(stop.exception.code))

    def test_python_dash_m_imagent_is_the_same_command(self):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        result = subprocess.run([sys.executable, "-m", "imagent", "--help"], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("search", "scan", "failed", "setup", "uninstall"):
            self.assertIn(command, result.stdout)


class NeedsSetupTests(IsolatedHome):
    def test_a_new_install_needs_setup(self):
        self.assertTrue(menu.needs_setup())

    def test_models_without_the_measurements_still_need_setup(self):
        conn = self.connect()
        with conn:
            set_model_settings(conn, SETTINGS)
        self.assertTrue(menu.needs_setup())

    def test_a_finished_setup_does_not(self):
        conn = self.connect()
        with conn:
            set_device_settings(conn, DEVICE, None)
            set_model_settings(conn, SETTINGS)
        self.assertFalse(menu.needs_setup())

    def test_asking_creates_neither_the_data_folder_nor_the_database(self):
        self.assertTrue(menu.needs_setup())
        self.assertFalse(self.home.exists())  # a command run after uninstall must not bring the folder back

    def test_a_command_run_before_setup_leaves_nothing_behind(self):
        with mock.patch.object(setup, "main"), mock.patch.object(setup, "say"), mock.patch.object(search, "main"):
            cli.main(["search", "red"])
        self.assertFalse(self.home.exists())

    def test_a_database_that_cannot_be_read_still_gets_the_menu(self):
        self.home.mkdir()
        config.DB_PATH.write_bytes(b"")  # there is a database file: it just cannot be read
        with mock.patch.object(menu, "init_db", side_effect=DatabaseProblem("damaged")):
            self.assertFalse(menu.needs_setup())


class MenuTests(IsolatedHome):
    def test_the_choices_start_with_search_and_end_with_exit_and_uninstall_is_not_in_the_menu(self):
        for failed in (0, 3):
            values = [choice.value for choice in menu.choices(failed)]
            self.assertEqual(values[0], menu.SEARCH[1])
            self.assertEqual(values[-1], menu.EXIT)
            self.assertNotIn("uninstall", values)
            self.assertEqual(menu.FAILED_COMMAND in values, failed > 0)

    def test_search_and_scan_are_only_offered_once_a_folder_has_been_added(self):
        without = [choice.value for choice in menu.choices(folders=False)]
        self.assertNotIn(menu.SEARCH[1], without)
        self.assertNotIn(menu.SCAN[1], without)
        self.assertNotIn(menu.DELETE_FOLDER[1], without)
        self.assertEqual(without[0], menu.MANAGE_FOLDERS[1])
        with_folder = [choice.value for choice in menu.choices(folders=True)]
        self.assertEqual(with_folder[:3], [menu.SEARCH[1], menu.SCAN[1], menu.MANAGE_FOLDERS[1]])

    def test_search_is_only_offered_once_an_image_is_indexed(self):
        self.assertNotIn(menu.SEARCH[1], [choice.value for choice in menu.choices(folders=True, indexed=False)])
        self.assertIn(menu.SEARCH[1], [choice.value for choice in menu.choices(folders=True, indexed=True)])

    def test_an_unreadable_database_still_gets_search_in_the_menu(self):
        with mock.patch.object(menu, "init_db", side_effect=DatabaseProblem("damaged")):
            self.assertTrue(menu.has_indexed_images())

    def test_an_unreadable_database_still_gets_the_full_menu(self):
        with mock.patch.object(menu, "init_db", side_effect=DatabaseProblem("damaged")):
            self.assertTrue(menu.has_folders())

    def _choose(self, choice):
        """Run the menu with ``choice`` picked; returns the arguments the command got."""
        with mock.patch.object(menu.questionary, "select") as select, \
                mock.patch.object(menu, "failed_count", return_value=0), mock.patch.object(menu.subprocess, "Popen") as popen:
            select.return_value.ask.return_value = choice
            popen.return_value.wait.return_value = 0
            with self.assertRaises(SystemExit):
                menu.main()
        return popen.call_args.args[0][3:] if popen.called else None

    def test_adding_a_folder_runs_add_which_asks_for_it(self):
        self.assertEqual(self._choose(menu.ADD_FOLDER[1]), ["add"])

    def _choose_in_order(self, *choices):
        """Run the menu with each of ``choices`` picked in turn; returns the arguments the command got (None if none ran)."""
        with mock.patch.object(menu.questionary, "select") as select, mock.patch.object(menu, "failed_count", return_value=0), \
                mock.patch.object(menu, "has_folders", return_value=True), mock.patch.object(menu.subprocess, "Popen") as popen:
            select.return_value.ask.side_effect = list(choices)
            popen.return_value.wait.return_value = 0
            try:
                menu.main()
            except SystemExit:
                pass
        return popen.call_args.args[0][3:] if popen.called else None

    def test_manage_folders_opens_a_menu_with_add_and_delete(self):
        self.assertEqual(self._choose_in_order(menu.MANAGE_FOLDERS[1], menu.ADD_FOLDER[1]), ["add"])
        self.assertEqual(self._choose_in_order(menu.MANAGE_FOLDERS[1], menu.DELETE_FOLDER[1]), ["delete"])

    def test_manage_folders_lists_the_added_folders_at_the_top_where_they_cannot_be_picked(self):
        conn = self.connect()
        with conn:
            for name in ("one", "two"):
                get_or_add_root(conn, str(self.work / name))
        with mock.patch.object(menu.questionary, "select") as select:
            select.return_value.ask.side_effect = [menu.MANAGE_FOLDERS[1], menu.BACK, menu.EXIT]
            menu.main()
        shown = select.call_args_list[1].kwargs["choices"]
        listed = [choice for choice in shown if isinstance(choice, questionary.Separator)]
        self.assertEqual(shown[:len(listed)], listed)  # above everything that can be picked
        self.assertEqual(sorted(choice.title.split("   (")[0].strip() for choice in listed if str(self.work) in choice.title),
                         [str(self.work / "one"), str(self.work / "two")])
        self.assertEqual([choice.value for choice in shown[len(listed):]], [menu.ADD_FOLDER[1], menu.DELETE_FOLDER[1], menu.BACK])

    def test_each_folder_is_listed_with_how_many_of_its_pictures_are_indexed(self):
        conn = self.connect()
        folder = self.work / "photos"
        with conn:
            root_id = get_or_add_root(conn, str(folder))
        self.assertEqual(menu.added_folders(), [f"{folder}   (not scanned yet)"])
        for number in range(2):
            add_indexed(conn, root_id, self.make_image(folder / f"{number}.png", shade=number))
        with conn:
            upsert_backlog(conn, str(folder / "new.png"), root_id, "t")
            upsert_backlog(conn, str(folder / "0.png"), root_id, "t")  # indexed, then changed: one picture, not two
            mark_root_scanned(conn, root_id)
        self.assertEqual(menu.added_folders(), [f"{folder}   (2/3 indexed)"])

    def test_manage_folders_lists_nothing_when_there_are_no_folders_or_they_cannot_be_read(self):
        for added in ([], None):
            self.assertFalse([choice for choice in menu.folder_choices(added) if isinstance(choice, questionary.Separator)])
        with mock.patch.object(menu, "init_db", side_effect=DatabaseProblem("damaged")):
            self.assertIsNone(menu.added_folders())

    def test_back_in_manage_folders_returns_to_the_main_menu(self):
        self.assertEqual(self._choose_in_order(menu.MANAGE_FOLDERS[1], menu.BACK, menu.SCAN[1]), ["scan"])
        self.assertIsNone(self._choose_in_order(menu.MANAGE_FOLDERS[1], menu.BACK, menu.EXIT))

    def test_other_choices_run_as_they_are(self):
        self.assertEqual(self._choose(menu.SCAN[1]), ["scan"])

    def test_help_and_settings_are_always_offered_just_before_exit_settings_last(self):
        for failed in (0, 3):
            values = [choice.value for choice in menu.choices(failed)]
            self.assertEqual(values[-3:], [menu.HELP[1], menu.SETTINGS[1], menu.EXIT])
        self.assertEqual(self._choose(menu.HELP[1]), ["help"])
        self.assertEqual(self._choose(menu.SETTINGS[1]), ["settings"])

    def test_open_after_indexing_opens_the_menu_only_in_a_terminal(self):
        for stdin, stdout, opened in ((True, True, True), (False, True, False), (True, False, False)):
            with mock.patch.object(menu.sys.stdin, "isatty", return_value=stdin), mock.patch.object(menu.sys.stdout, "isatty", return_value=stdout), \
                    mock.patch.object(menu, "main") as main:
                menu.open_after_indexing()
            self.assertEqual(main.called, opened)

    def test_the_menu_after_indexing_opens_after_a_blank_line(self):
        calls = []
        with mock.patch.object(menu.sys.stdin, "isatty", return_value=True), mock.patch.object(menu.sys.stdout, "isatty", return_value=True), \
                mock.patch.object(menu.questionary, "print", side_effect=lambda *a, **k: calls.append(("print", a))), \
                mock.patch.object(menu, "main", side_effect=lambda: calls.append("menu")):
            menu.open_after_indexing()
        self.assertEqual(calls, [("print", ("",)), "menu"])

    def test_back_in_a_command_shows_the_main_menu_again(self):
        with mock.patch.object(menu.questionary, "select") as select, mock.patch.object(menu, "failed_count", return_value=0), \
                mock.patch.object(menu.subprocess, "Popen") as popen:
            select.return_value.ask.side_effect = [menu.SETTINGS[1], menu.EXIT]
            popen.return_value.wait.return_value = menu.BACK_EXIT_CODE
            menu.main()
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(select.call_count, 2)

    def test_exit_closes_the_menu_without_running_anything(self):
        with mock.patch.object(menu.questionary, "select") as select, mock.patch.object(menu, "failed_count", return_value=0), \
                mock.patch.object(menu.subprocess, "Popen") as popen:
            select.return_value.ask.return_value = menu.EXIT
            menu.main()
        popen.assert_not_called()



if __name__ == "__main__":
    unittest.main()
