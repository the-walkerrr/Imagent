import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from imagent import config
from imagent.commands import setup
from imagent.db.operations import get_or_add_root
from imagent.commands import uninstall
from tests.support import IsolatedHome, add_indexed


def _model(name):
    return SimpleNamespace(model=name)


class InstallRecordTests(IsolatedHome):
    def test_a_model_is_recorded_once(self):
        setup._remember_pulled("vision")
        setup._remember_pulled("vision:latest")
        self.assertEqual(config.load_install_record(), {"ollama_models": ["vision:latest"]})

    def test_only_models_that_were_downloaded_are_recorded(self):
        client = mock.Mock()
        client.list.return_value = SimpleNamespace(models=[_model("had-before:latest")])
        client.pull.return_value = iter([SimpleNamespace(status="done", total=None, completed=None)])
        with contextlib.redirect_stdout(io.StringIO()):
            setup._pull_models(client, ["had-before", "new-one:1b"])
        self.assertEqual(config.load_install_record(), {"ollama_models": ["new-one:1b"]})

    def ensure(self, which="/usr/bin/ollama", answers=None, locked=False, private=None):
        """Run ensure_ollama_installed with ``which`` as the program on PATH, ``answers`` as the version a running server gives, and
        ``private`` as Imagent's own program (None: it has none). Returns the stand-in for install_ollama."""
        with mock.patch.object(setup, "say"), mock.patch.object(setup, "install_ollama") as install, \
                mock.patch.object(setup.shutil, "which", return_value=which), \
                mock.patch.object(config, "private_ollama_binary", return_value=private), \
                mock.patch("imagent.vlm.client.server_version", return_value=answers):
            setup.ensure_ollama_installed(locked=locked)
        return install

    def test_setup_uses_the_ollama_that_is_there_and_installs_nothing(self):
        install = self.ensure()
        install.assert_not_called()
        self.assertEqual(config.installed_tools(), [])
        self.assertEqual(config.load_config(), {"ollama_runtime": "system"})

    def test_an_ollama_that_is_running_but_not_on_path_is_the_users_too(self):
        install = self.ensure(which=None, answers=(0, 40, 0))  # the Ollama app answers, its program is not on PATH
        install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_no_ollama_at_all_installs_imagents_own_and_uses_it_at_its_own_address(self):
        install = self.ensure(which=None)
        install.assert_called_once_with()
        self.assertEqual(config.load_config(), {"ollama_runtime": "private", "ollama_host": config.PRIVATE_OLLAMA_HOST})

    def choose_for(self, models, requires, version, which="/usr/bin/ollama", runtime=None):
        if runtime:
            config.save_config({"ollama_runtime": runtime})
        with mock.patch.object(setup, "say"), mock.patch.object(setup, "install_ollama") as install, \
                mock.patch.object(setup.shutil, "which", return_value=which), \
                mock.patch.object(config, "private_ollama_binary", return_value=None), \
                mock.patch.object(setup, "fetch_model_requires", side_effect=lambda name: requires.get(name)), \
                mock.patch("imagent.vlm.client.server_version", return_value=version):
            setup.ensure_ollama_installed(models=models)
        return install

    def test_a_system_ollama_older_than_a_model_asks_is_passed_over_for_imagents_own(self):
        install = self.choose_for(("v:1b", "e:1b", "t:1b"), {"v:1b": (0, 32, 12)}, (0, 30, 0))
        install.assert_called_once_with()
        self.assertEqual(config.load_config(), {"ollama_runtime": "private", "ollama_host": config.PRIVATE_OLLAMA_HOST})

    def test_a_system_ollama_that_is_new_enough_for_every_model_is_used(self):
        install = self.choose_for(("v:1b", "e:1b", "t:1b"), {"v:1b": (0, 30, 0)}, (0, 30, 0))
        install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_the_version_of_the_program_is_used_when_no_server_is_running(self):
        with mock.patch.object(setup, "_ollama_command_version", return_value=(0, 30, 0)):
            install = self.choose_for(("v:1b",), {"v:1b": (0, 32, 12)}, None)
        install.assert_called_once_with()

    def test_a_version_that_cannot_be_told_or_a_model_no_copy_of_imagents_could_run_keeps_the_system_ollama(self):
        with mock.patch.object(setup, "_ollama_command_version", return_value=None):
            self.choose_for(("v:1b",), {"v:1b": (9, 0, 0)}, None).assert_not_called()
        config.save_config({})
        self.choose_for(("v:1b",), {"v:1b": (9, 0, 0)}, (0, 30, 0)).assert_not_called()  # newer than Imagent's newest: the model is the problem
        self.assertEqual(config.ollama_runtime(), "system")

    def test_a_system_ollama_chosen_earlier_in_this_setup_is_kept_when_the_models_change(self):
        install = self.choose_for(("v:1b",), {"v:1b": (0, 32, 12)}, (0, 30, 0), runtime="system")
        install.assert_not_called()  # what was downloaded into it is taken off by download_and_verify if it proves too old
        self.assertEqual(config.ollama_runtime(), "system")

    def test_imagents_own_copy_is_used_again_without_installing_or_looking_at_the_system(self):
        with mock.patch.object(setup, "say"), mock.patch.object(setup, "install_ollama") as install, \
                mock.patch.object(config, "private_ollama_binary", return_value="/tools/ollama"), \
                mock.patch.object(setup.shutil, "which") as which:
            setup.ensure_ollama_installed()
        install.assert_not_called()
        which.assert_not_called()
        self.assertEqual(config.load_config(), {})  # an earlier Imagent chose it; nothing is written for that

    def test_a_chosen_private_ollama_that_is_gone_is_installed_again_and_a_chosen_system_one_is_not_replaced_once_setup_is_done(self):
        config.save_config({"ollama_runtime": "private", "ollama_host": config.PRIVATE_OLLAMA_HOST})
        self.ensure(which="/usr/bin/ollama").assert_called_once_with()
        config.save_config({"ollama_runtime": "system"})
        install = self.ensure(which=None, locked=True)  # its models are in the user's Ollama: another one would not have them
        install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_an_unfinished_setup_whose_system_ollama_is_gone_moves_to_imagents_own(self):
        config.save_config({"ollama_runtime": "system", "pending_models": {"vlm": "v:1b", "embedding": "", "text": ""}})
        self.ensure(which=None).assert_called_once_with()
        self.assertEqual(config.ollama_runtime(), "private")
        self.assertEqual(config.load_config()["pending_models"]["vlm"], "v:1b")  # what was typed is kept

    def test_saving_the_address_keeps_which_ollama_it_is_and_drops_the_names_kept_while_setup_was_unfinished(self):
        config.save_config({"ollama_runtime": "private", "pending_models": {"vlm": "v:1b", "embedding": "", "text": ""}})
        setup._save_host(config.PRIVATE_OLLAMA_HOST)
        self.assertEqual(config.load_config(), {"ollama_host": config.PRIVATE_OLLAMA_HOST, "ollama_runtime": "private"})

    def test_a_missing_or_damaged_record_reads_as_empty(self):
        self.assertEqual(config.load_install_record(), {})
        self.home.mkdir(parents=True)
        (self.home / "install_record.json").write_text("[1,")
        self.assertEqual(config.load_install_record(), {})


class StatsTests(IsolatedHome):
    def test_no_database_gives_unknowns_not_a_crash(self):
        stats = uninstall.read_stats()
        self.assertIsNone(stats["images"])
        self.assertEqual(stats["folders"], [])

    def test_counts_come_from_the_database(self):
        conn = self.connect()
        with conn:
            root_id = get_or_add_root(conn, str(self.work))
        add_indexed(conn, root_id, self.make_image(self.work / "a.png", 1))
        add_indexed(conn, root_id, self.make_image(self.work / "b.png", 2))
        stats = uninstall.read_stats()
        self.assertEqual((stats["images"], stats["queued"], stats["errors"]), (2, 0, 0))
        self.assertEqual(stats["folders"], [str(self.work)])


class PlanTests(IsolatedHome):
    def test_only_recorded_and_present_models_are_planned(self):
        config.save_install_record({"ollama_models": ["ours:latest", "removed-already:latest"]})
        stats = {"locked_models": ["ours:latest", "theirs:latest"]}
        with mock.patch.object(uninstall, "_installed_models",
                               return_value={"ours:latest": 5, "theirs:latest": 9, "other:latest": 1}):
            plan = uninstall.make_plan("http://x", stats)
        self.assertEqual(plan["models"], [("ours:latest", 5)])
        self.assertEqual(plan["models_gone"], ["removed-already:latest"])
        self.assertEqual(plan["not_recorded"], ["theirs:latest"])

    def test_a_locked_copy_is_counted_with_the_model_it_was_copied_from(self):
        config.save_install_record({"ollama_models": ["ours:latest", "imagent-pin/ours:abc"]})
        with mock.patch.object(uninstall, "_installed_models", return_value={"ours:latest": 5, "imagent-pin/ours:abc": 5}), \
                mock.patch.object(uninstall, "_installed_digests", return_value={"ours:latest": "d1", "imagent-pin/ours:abc": "d1"}):
            plan = uninstall.make_plan("http://x", {"locked_models": []})
        self.assertEqual(len(plan["models"]), 2)  # both are removed
        self.assertEqual(plan["models_size"], 5)  # but they take the space of one

    def test_models_with_different_digests_are_all_counted(self):
        config.save_install_record({"ollama_models": ["a:latest", "b:latest"]})
        with mock.patch.object(uninstall, "_installed_models", return_value={"a:latest": 5, "b:latest": 7}), \
                mock.patch.object(uninstall, "_installed_digests", return_value={"a:latest": "d1", "b:latest": "d2"}):
            plan = uninstall.make_plan("http://x", {"locked_models": []})
        self.assertEqual(plan["models_size"], 12)

    def test_without_digests_every_model_is_counted(self):
        config.save_install_record({"ollama_models": ["a:latest", "b:latest"]})
        with mock.patch.object(uninstall, "_installed_models", return_value={"a:latest": 5, "b:latest": 7}), \
                mock.patch.object(uninstall, "_installed_digests", return_value={}):
            plan = uninstall.make_plan("http://x", {"locked_models": []})
        self.assertEqual(plan["models_size"], 12)

    def test_an_unreachable_ollama_removes_no_model(self):
        config.save_install_record({"ollama_models": ["ours:latest"]})
        with mock.patch.object(uninstall, "_installed_models", return_value=None):
            plan = uninstall.make_plan(None, {"locked_models": []})
        self.assertEqual(plan["models"], [])
        self.assertEqual(plan["models_unreachable"], ["ours:latest"])


    def test_the_tools_setup_installed_are_part_of_the_plan(self):
        (self.tools / "ollama").mkdir(parents=True)
        config.save_tool_info(self.tools / "ollama", "Ollama", "Runs the AI models.", "0.40.17")
        (self.tools / "stray").mkdir()  # a folder without the info file is not Imagent's to offer
        with mock.patch.object(uninstall, "_installed_models", return_value={}):
            plan = uninstall.make_plan(None, {"locked_models": []})
        self.assertEqual([(tool["name"], tool["version"], tool["path"]) for tool in plan["tools"]],
                         [("Ollama", "0.40.17", self.tools / "ollama")])


CODE = "aB3dE5gH7j"


class DurationTests(unittest.TestCase):
    def test_minutes_hours_and_days_join_once_a_minute_an_hour_or_a_day_is_crossed(self):
        for milliseconds, shown in ((45_000, "45 s"), (59_999, "59 s"), (60_000, "1 min 0 s"), (3_599_000, "59 min 59 s"),
                                    (3_600_000, "1 h 0 min 0 s"), (3_725_000, "1 h 2 min 5 s"),
                                    (86_399_000, "23 h 59 min 59 s"), (86_400_000, "1 d 0 h 0 min 0 s"),
                                    (183_845_000, "2 d 3 h 4 min 5 s")):
            self.assertEqual(uninstall._fmt_duration(milliseconds), shown)


class ConfirmationTests(unittest.TestCase):
    def ask(self, answers, images=12):
        with mock.patch("builtins.input", side_effect=answers), mock.patch.object(uninstall, "make_final_code", return_value=CODE), \
                contextlib.redirect_stdout(io.StringIO()):
            return uninstall.confirm_three_times({"images": images})

    def test_three_right_answers_confirm(self):
        self.assertTrue(self.ask(["yes", "12", CODE]))

    def test_each_wrong_answer_cancels(self):
        self.assertFalse(self.ask(["no"]))
        self.assertFalse(self.ask(["yes", "11"]))
        self.assertFalse(self.ask(["yes", "12", "uninstall imagent"]))

    def test_final_code_is_ten_random_letters_and_digits(self):
        codes = {uninstall.make_final_code() for _ in range(20)}
        self.assertGreater(len(codes), 1)
        for code in codes:
            self.assertEqual(len(code), 10)
            self.assertTrue(code.isalnum() and code.isascii())

    def test_no_database_means_the_count_to_type_is_zero(self):
        self.assertTrue(self.ask(["YES", "0", CODE], images=None))


class DeleteTests(IsolatedHome):
    def setUp(self):
        super().setUp()
        self.data = self.work / "Imagent"
        self.data.mkdir()
        (self.data / "imagent.db").write_bytes(b"db")
        for target, name, value in ((config, "IMAGENT_HOME", self.data), (config, "DB_PATH", self.data / "imagent.db"),
                                    (config, "CONFIG_PATH", self.data / "config.json")):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_delete(self, models=()):
        plan = uninstall.make_plan(None, {"locked_models": []})
        plan["models"] = list(models)
        with mock.patch.object(uninstall, "_call") as call, contextlib.redirect_stdout(io.StringIO()):
            problems = uninstall.delete_everything(plan, "http://x")
        return problems, call

    def test_the_data_folder_and_the_models_go(self):
        problems, call = self.run_delete(models=[("ours:latest", 5)])
        self.assertEqual(problems, [])
        self.assertFalse(self.data.exists())
        call.assert_called_once_with("http://x", "DELETE", "/api/delete", {"model": "ours:latest"}, timeout=120)

    def test_a_failed_model_removal_is_reported_and_the_rest_continues(self):
        plan = uninstall.make_plan(None, {"locked_models": []})
        plan["models"] = [("ours:latest", 5)]
        with mock.patch.object(uninstall, "_call", side_effect=OSError("down")), contextlib.redirect_stdout(io.StringIO()):
            problems = uninstall.delete_everything(plan, "http://x")
        self.assertEqual(len(problems), 1)
        self.assertIn("ollama rm ours:latest", problems[0])
        self.assertFalse(self.data.exists())

    def test_the_hidden_default_folder_name_is_deleted(self):
        hidden = self.work / ".imagent"
        hidden.mkdir()
        (hidden / "imagent.db").write_bytes(b"db")
        with mock.patch.object(config, "IMAGENT_HOME", hidden):
            problems, _ = self.run_delete()
        self.assertEqual(problems, [])
        self.assertFalse(hidden.exists())

    def test_a_folder_not_named_like_imagents_is_never_deleted(self):
        other = self.work / "Documents"
        other.mkdir()
        with mock.patch.object(config, "IMAGENT_HOME", other):
            problems, _ = self.run_delete()
        self.assertTrue(other.exists())
        self.assertEqual(len(problems), 1)


class MainTests(IsolatedHome):
    def run_main(self, answers):
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with mock.patch.object(sys, "stdin", stdin), mock.patch("builtins.input", side_effect=answers) as asked, \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exit_info:
                uninstall.main()
        self.questions = [call.args[0] for call in asked.call_args_list]  # input() prints its question itself, so it is not in ``out``
        return exit_info.exception.code, out.getvalue()

    def test_no_terminal_stops_before_anything(self):
        stdin = mock.Mock()
        stdin.isatty.return_value = False
        with mock.patch.object(sys, "stdin", stdin), self.assertRaisesRegex(SystemExit, "interactive terminal"):
            uninstall.main()

    def test_declining_deletes_nothing(self):
        self.home.mkdir(parents=True)
        config.DB_PATH.write_bytes(b"db")
        with mock.patch.object(uninstall, "_ollama", return_value=contextlib.nullcontext(None)):
            code, _ = self.run_main(["no"])
        self.assertNotEqual(code, 0)
        self.assertTrue(config.DB_PATH.exists())

    def test_when_it_is_done_it_says_how_to_remove_the_program_itself(self):
        data = self.work / "Imagent"
        data.mkdir()
        (data / "imagent.db").write_bytes(b"db")
        with mock.patch.object(config, "IMAGENT_HOME", data), mock.patch.object(config, "DB_PATH", data / "imagent.db"), \
                mock.patch.object(config, "CONFIG_PATH", data / "config.json"), \
                mock.patch.object(uninstall, "_ollama", return_value=contextlib.nullcontext(None)), \
                mock.patch.object(uninstall, "make_final_code", return_value=CODE):
            code, out = self.run_main(["yes", "0", CODE])
        self.assertEqual(code, 0)
        self.assertFalse(data.exists())
        self.assertIn("pipx uninstall imagent-cli", out)

    def main_with_a_tool(self, answers, installed=True):
        """Run main() with Imagent's data and, when ``installed``, its own Ollama (with a file in it, like the real one has)."""
        data = self.work / "Imagent"
        data.mkdir()
        (data / "imagent.db").write_bytes(b"db")
        if installed:
            (self.tools / "ollama" / "program").mkdir(parents=True)
            (self.tools / "ollama" / "program" / "ollama").write_bytes(b"x" * 2000)
            config.save_tool_info(self.tools / "ollama", "Ollama", "Runs the AI models.", "0.40.17")
        with mock.patch.object(config, "IMAGENT_HOME", data), mock.patch.object(config, "DB_PATH", data / "imagent.db"), \
                mock.patch.object(config, "CONFIG_PATH", data / "config.json"), \
                mock.patch.object(uninstall, "_ollama", return_value=contextlib.nullcontext(None)), \
                mock.patch.object(uninstall, "make_final_code", return_value=CODE):
            return self.run_main(answers)

    def test_each_tool_is_described_and_asked_about_after_the_data_is_gone(self):
        code, out = self.main_with_a_tool(["yes", "0", CODE, "y"])
        self.assertEqual(code, 0)
        self.assertIn("Ollama 0.40.17: Runs the AI models.", out)
        self.assertEqual(len(self.questions), 4)  # three confirmations, then the question about Ollama
        self.assertIn("Remove Ollama too? [y/N]", self.questions[-1])
        self.assertLess(out.index("Deleted the data folder"), out.index("Ollama 0.40.17"))
        self.assertIn("Removed Ollama", out)
        self.assertFalse(self.tools.exists())  # the folder and the then-empty tools folder

    def test_the_default_answer_keeps_the_tool_and_says_where_it_is(self):
        code, out = self.main_with_a_tool(["yes", "0", CODE, ""])
        self.assertEqual(code, 0)
        self.assertTrue((self.tools / "ollama" / "program" / "ollama").exists())
        self.assertIn(f"Ollama was kept. To remove it later, delete the folder {self.tools / 'ollama'}", out)

    def test_declining_the_confirmations_never_gets_as_far_as_the_tools(self):
        code, out = self.main_with_a_tool(["no"])
        self.assertNotEqual(code, 0)
        self.assertEqual(len(self.questions), 1)  # the first confirmation, and no more
        self.assertTrue((self.tools / "ollama").exists())

    def test_without_a_tool_nothing_is_asked(self):
        code, out = self.main_with_a_tool(["yes", "0", CODE], installed=False)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.questions), 3)

    def test_a_kept_tool_is_offered_again_by_a_later_uninstall_even_with_no_data_left(self):
        (self.tools / "ollama").mkdir(parents=True)
        config.save_tool_info(self.tools / "ollama", "Ollama", "Runs the AI models.", "0.40.17")
        code, out = self.run_main_with_nothing_else(["y"])
        self.assertEqual(code, 0)
        self.assertIn("already removed", out)
        self.assertIn("Removed Ollama", out)
        self.assertFalse(self.tools.exists())

    def run_main_with_nothing_else(self, answers):
        with mock.patch.object(uninstall, "_ollama", return_value=contextlib.nullcontext(None)):
            return self.run_main(answers)

    def test_a_tool_whose_folder_is_not_in_the_tools_folder_is_never_deleted(self):
        elsewhere = self.work / "Documents"
        elsewhere.mkdir()
        (elsewhere / "keep.txt").write_text("mine")
        tool = {"name": "Ollama", "description": "", "version": "", "path": elsewhere}
        with mock.patch("builtins.input", return_value="y"), contextlib.redirect_stdout(io.StringIO()):
            problems = uninstall.offer_tool_removal([tool])
        self.assertTrue((elsewhere / "keep.txt").exists())
        self.assertEqual(len(problems), 1)

    def test_with_nothing_to_remove_it_still_says_how_to_remove_the_program(self):
        with mock.patch.object(uninstall, "_ollama", return_value=contextlib.nullcontext(None)):
            stdin = mock.Mock()
            stdin.isatty.return_value = True
            with mock.patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(io.StringIO()) as out:
                uninstall.main()
        self.assertIn("Nothing to uninstall", out.getvalue())
        self.assertIn("pipx uninstall imagent-cli", out.getvalue())


if __name__ == "__main__":
    unittest.main()
