"""Reading one pasted model set from the AI's answer: tolerant of how it is written, strict about what it holds."""

import contextlib
import hashlib
import io
import sys
import tarfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ollama import ResponseError
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from imagent import config
from imagent.db.operations import get_device_settings, get_keep_deleted, set_device_settings
from imagent.commands import setup
from tests.support import DEVICE, IsolatedHome

EXPECTED = ("qwen2.5vl:7b", "bge-m3:567m", "qwen3:8b")  # (vlm, embedding, text), the order ask_models uses
PASTED = "qwen2.5vl:7b,qwen3:8b,bge-m3:567m"  # the order the AI is asked for: vision, text, embedding


class ParseModelSetTests(unittest.TestCase):
    def test_one_line_comma_separated(self):
        self.assertEqual(setup.parse_model_set(PASTED), EXPECTED)

    def test_decoration_spaces_and_other_separators_are_ignored(self):
        for raw in (
            f"`{PASTED}`",
            f"```{PASTED}```",
            "  qwen2.5vl:7b , qwen3:8b , bge-m3:567m  ",
            '"qwen2.5vl:7b","qwen3:8b","bge-m3:567m"',
            "qwen2.5vl:7b;qwen3:8b;bge-m3:567m",
            "qwen2.5vl:7b\nqwen3:8b\nbge-m3:567m",
            "[qwen2.5vl:7b, qwen3:8b, bge-m3:567m]",
        ):
            self.assertEqual(setup.parse_model_set(raw), EXPECTED, repr(raw))

    def test_a_model_from_another_registry_or_a_user(self):
        raw = "hf.co/org/model-GGUF:Q4_K_M,user/chat:7b,nomic-embed-text"
        self.assertEqual(setup.parse_model_set(raw), ("hf.co/org/model-GGUF:Q4_K_M", "nomic-embed-text", "user/chat:7b"))

    def test_the_wrong_number_of_names_is_not_readable(self):
        self.assertIsNone(setup.parse_model_set("qwen2.5vl:7b,qwen3:8b"))
        self.assertIsNone(setup.parse_model_set(PASTED + ",extra:1b"))
        self.assertIsNone(setup.parse_model_set("qwen2.5vl:7b"))
        self.assertIsNone(setup.parse_model_set(""))

    def test_none_or_a_bad_name_is_not_readable(self):
        self.assertIsNone(setup.parse_model_set("NONE,qwen3:8b,bge-m3:567m"))
        self.assertIsNone(setup.parse_model_set("<vision model name>:<tag>,qwen3:8b,bge-m3:567m"))
        self.assertIsNone(setup.parse_model_set("qwen2.5vl:7b,,bge-m3:567m"))
        self.assertIsNone(setup.parse_model_set("Set 1: qwen2.5vl:7b,qwen3:8b,bge-m3:567m"))  # text around it


class ModelScreenTests(unittest.TestCase):
    """ask_models is one screen of editable rows: names are typed in place, and the paste row exists only after the prompt was copied."""

    DOWN, ENTER, CLEAR_LINE = "\x1b[B", "\r", "\x15"

    def run_screen(self, keys, *args, copied=True, extra_keys_after_failed_copy=""):
        """Run ask_models with these keystrokes; a watchdog presses Ctrl+C so a stuck screen fails instead of hanging."""
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            def offer(*args):
                pipe.send_text(extra_keys_after_failed_copy)
                return False
            watchdog = threading.Timer(10, lambda: pipe.send_text("\x03"))
            watchdog.start()
            try:
                with mock.patch.object(setup, "say"), \
                        mock.patch.object(setup, "build_ai_prompt", return_value="prompt"), \
                        mock.patch.object(setup, "copy_to_clipboard", return_value=copied), \
                        mock.patch.object(setup, "offer_prompt_copy", side_effect=offer) as offer_copy:
                    pipe.send_text(keys)
                    self.offer_copy = offer_copy
                    return setup.ask_models(*args)
            finally:
                watchdog.cancel()

    def test_names_are_typed_in_the_rows_in_order(self):
        keys = "a:1\rb:2\rc:3\r" + self.DOWN + self.ENTER  # rows: vision, text, embedding; then Down from "Ask AI" to Continue
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))

    def test_names_that_are_already_set_are_kept_and_you_start_on_continue(self):
        keys = self.ENTER  # all three are filled in, so the screen opens on Continue
        self.assertEqual(self.run_screen(keys, "a:1", "b:2", "c:3"), ("a:1", "b:2", "c:3"))

    def test_a_pasted_line_with_a_label_is_cleaned(self):
        keys = "VLM_1=`a:1`\rb:2\rc:3\r" + self.DOWN + self.ENTER
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))

    def test_a_bad_name_keeps_you_in_the_row_until_it_is_fixed_or_cleared(self):
        keys = "bad name\r" + self.CLEAR_LINE + "a:1\rb:2\rc:3\r" + self.DOWN + self.ENTER
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))

    def test_continue_does_nothing_until_all_three_names_are_set(self):
        keys = (
            "\r\r" + "c:3\r"            # skip the VLM and embedding rows, fill the text row (focus ends on Ask AI)
            + self.DOWN + self.ENTER       # Continue, pressed too early: nothing happens
            + self.DOWN + "a:1\rb:2\r"     # wrap to the VLM row, fill it and the embedding row (focus ends on the text row)
            + self.DOWN * 2 + self.ENTER   # Ask AI, Continue
        )
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))

    def test_asking_the_ai_adds_the_paste_row_and_a_good_paste_fills_all_three(self):
        keys = self.DOWN * 3 + self.ENTER + "a:1,b:2,c:3\r"  # Ask AI, paste: no separate Continue
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))  # pasted as vision, text, embedding

    def test_an_unreadable_paste_is_cleared_and_the_row_stays(self):
        keys = self.DOWN * 3 + self.ENTER + "garbage\r" + "a:1,b:2,c:3\r"
        self.assertEqual(self.run_screen(keys), ("a:1", "c:3", "b:2"))

    def test_without_a_clipboard_the_prompt_is_printed_and_the_screen_comes_back_with_the_paste_row(self):
        result = self.run_screen(self.DOWN * 3 + self.ENTER, copied=False, extra_keys_after_failed_copy="a:1,b:2,c:3\r")
        self.assertEqual(result, ("a:1", "c:3", "b:2"))
        self.offer_copy.assert_called_once()

    def test_the_models_that_failed_here_are_passed_on_to_the_prompt(self):
        failed = {"big:70b": "did not work on this computer."}
        self.run_screen(self.DOWN * 3 + self.ENTER, "", "", "", failed, copied=False, extra_keys_after_failed_copy="a:1,b:2,c:3\r")
        self.offer_copy.assert_called_once_with(failed)

    def test_ctrl_c_cancels_the_setup(self):
        with self.assertRaises(SystemExit):
            self.run_screen("\x03")


if __name__ == "__main__":
    unittest.main()


class AiPromptTests(unittest.TestCase):
    prompt = None

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(setup, "system_details", return_value="- RAM: 8 GB"):
            cls.prompt = setup.build_ai_prompt()

    def test_the_embedding_model_is_counted_with_the_vision_model_when_indexing(self):
        indexing = next(line for line in self.prompt.splitlines() if line.strip().startswith("- indexing:"))
        self.assertIn("vision model AND the embedding model are loaded at the same time", indexing)
        self.assertIn("compute buffers", indexing)  # the embedding model takes more memory than its weight file

    def test_the_embedding_model_is_counted_with_the_text_model_when_searching(self):
        searching = next(line for line in self.prompt.splitlines() if line.strip().startswith("- searching:"))
        self.assertIn("text model AND the embedding model are loaded at the same time", searching)

    def test_shared_memory_is_not_taken_to_be_all_usable_by_the_gpu(self):
        self.assertIn('if "GPU memory usable" is listed above, it is the figure to use', self.prompt)
        self.assertIn("do not look it up", self.prompt)

    def test_the_prompt_lets_the_model_estimate_memory_instead_of_declining_a_set(self):
        self.assertIn("estimate them and leave a safety margin", self.prompt)
        self.assertIn("verified the tag and capabilities", self.prompt)

    def test_memory_is_a_limit_and_not_a_reason_to_choose_big_models(self):
        self.assertIn("not the largest that fit", self.prompt)
        self.assertIn("only an upper limit, not a target", self.prompt)
        self.assertIn("Do not choose a model because it is the largest that fits", self.prompt)

    def test_the_text_model_is_the_vision_model_by_default(self):
        self.assertIn("By default the text model is the same model as the vision model", self.prompt)
        self.assertIn("do not give a larger text model than the vision model", self.prompt)

    def test_a_set_with_the_same_model_twice_is_accepted_by_the_parser(self):
        self.assertIn("write its name twice", self.prompt)
        self.assertEqual(setup.parse_model_set("qwen2.5vl:7b,qwen2.5vl:7b,bge-m3:567m"),
                         ("qwen2.5vl:7b", "bge-m3:567m", "qwen2.5vl:7b"))


class GpuMemoryDetailTests(unittest.TestCase):
    def details(self, metal_gb):
        with mock.patch.object(setup, "_metal_gpu_memory_gb", return_value=metal_gb):
            return setup.system_details()

    def test_the_gpu_memory_metal_reports_is_listed(self):
        self.assertIn("- GPU memory usable (reported by Metal for this computer): 5.3 GB", self.details(5.33))

    def test_no_gpu_memory_line_when_metal_cannot_be_asked(self):
        self.assertNotIn("GPU memory usable", self.details(None))

    def test_metal_is_not_asked_outside_macos(self):
        with mock.patch.object(setup.platform, "system", return_value="Linux"):
            self.assertIsNone(setup._metal_gpu_memory_gb())


class MeasureAgainTests(IsolatedHome):
    """Setup run again: when the computer is measured again."""
    settings = {"vlm_model": "vlm", "embedding_model": "emb"}

    def setUp(self):
        super().setUp()
        self.conn = self.connect()
        self.client = SimpleNamespace(list=lambda: SimpleNamespace(models=[SimpleNamespace(model="vlm", digest="d1")]))
        self.measured = {**DEVICE, "num_ctx": 4096, "one_model_at_a_time": True}
        patchers = (mock.patch.object(setup, "ollama_client", return_value=contextlib.nullcontext(self.client)),
                    mock.patch.object(setup, "measure_computer", return_value=(self.measured, None)))
        self.measure = [patcher.start() for patcher in patchers][1]
        for patcher in patchers:
            self.addCleanup(patcher.stop)

    def store(self, digest="d1", apart=False):
        with self.conn:
            set_device_settings(self.conn, {**DEVICE, "one_model_at_a_time": apart}, digest)

    def run_it(self):
        setup.measure_again_if_needed(self.settings, "http://localhost:11434")

    def test_a_computer_measured_with_this_vision_model_and_both_models_together_is_not_measured_again(self):
        for apart in (False, True):
            self.store(apart=apart)
            self.run_it()
        self.measure.assert_not_called()

    def test_a_computer_measured_before_the_two_models_were_tried_together_is_measured_again_with_both(self):
        self.store(apart=None)
        self.run_it()
        self.measure.assert_called_once_with(self.client, "vlm", "emb")
        found = get_device_settings(self.conn)
        self.assertEqual((found["num_ctx"], found["one_model_at_a_time"]), (4096, True))

    def test_a_changed_vision_model_is_not_measured_again_because_the_models_are_locked(self):
        self.store(digest="old")
        self.run_it()
        self.measure.assert_not_called()


class FailedModelsInThePromptTests(unittest.TestCase):
    def prompt(self, failed=None):
        with mock.patch.object(setup, "system_details", return_value="- RAM: 8 GB"):
            return setup.build_ai_prompt(failed)

    def test_without_a_failure_the_prompt_does_not_mention_one(self):
        self.assertNotIn("already failed", self.prompt())
        self.assertNotIn("already failed", self.prompt({}))

    def test_each_model_that_failed_is_listed_with_why_and_is_not_to_be_suggested_again(self):
        prompt = self.prompt({"qwen2.5vl:72b": "did not work on this computer at any picture size worth using (last problem: Ollama ran\nout of memory).",
                              "x:1b": "is not a vision model."})
        self.assertIn("## Models that already failed on this computer", prompt)
        self.assertIn("- qwen2.5vl:72b did not work on this computer at any picture size worth using (last problem: Ollama ran out of memory).", prompt)
        self.assertIn("- x:1b is not a vision model.", prompt)
        self.assertIn("Do not suggest any of them", prompt)
        self.assertLess(prompt.index("already failed"), prompt.index("## The three models"))  # the AI reads it before it chooses

    def test_the_prompt_copied_to_the_clipboard_has_the_failures(self):
        with mock.patch.object(setup, "copy_to_clipboard", return_value=True) as copy, mock.patch.object(setup, "say"):
            with mock.patch.object(setup, "system_details", return_value="- RAM: 8 GB"):
                setup.offer_prompt_copy({"x:1b": "is not a vision model."})
        self.assertIn("- x:1b is not a vision model.", copy.call_args.args[0])


class FakeOllama:
    """A server that downloads, copies and deletes models in memory, and says what each can do by its first letter: v(ision), e(mbedding), t(ext)."""

    def __init__(self, installed=()):
        self.models = {name: f"sha256:{name.replace(':', '')}{'0' * 20}" for name in installed}
        self.deleted = []

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=name, digest=digest, size=1) for name, digest in self.models.items()])

    def pull(self, name, stream=True):
        self.models[name] = f"sha256:{name.replace(':', '')}{'0' * 20}"
        return iter([])

    def copy(self, source, target):
        self.models[target] = self.models[source]

    def delete(self, name):
        self.deleted.append(name)
        del self.models[name]

    def show(self, name):
        kind = name.split("/")[-1][0]
        return SimpleNamespace(capabilities={"v": ["completion", "vision"], "e": ["embedding"], "t": ["completion"]}[kind])

    def embed(self, **request):
        return SimpleNamespace(embeddings=[[0.0, 0.0, 0.0]])


class WhenTheComputerCannotRunAModelTests(IsolatedHome):
    """Setup measured the computer and a model did not work: which model is blamed, what is taken off the disk, and what is asked next."""

    def setUp(self):
        super().setUp()
        self.server = FakeOllama()
        patchers = (mock.patch.object(setup, "ollama_client", side_effect=lambda host: contextlib.nullcontext(self.server)),
                    mock.patch.object(setup, "_pull_with_progress", side_effect=lambda client, name: client.pull(name)),  # no progress bar
                    mock.patch.object(setup, "say"))
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_it(self, failing, vlm="v:1b", embedding="e:1b", text="t:1b"):
        """Download the three models, then measure with ``failing`` as the model that does not run ('vlm' or 'embedding')."""
        def measure(client, vlm_model, embedding_model):
            return None, {vlm_model if failing == "vlm" else embedding_model: "did not work on this computer."}
        with mock.patch.object(setup, "measure_computer", side_effect=measure):
            return setup.download_and_verify("http://localhost:11434", vlm, embedding, text)

    def record(self):
        return config.load_install_record()

    def test_the_failing_model_is_named_as_typed_so_that_only_its_row_is_asked_again(self):
        settings, problems = self.run_it("vlm")
        self.assertIsNone(settings)
        self.assertEqual(problems, {"v:1b": "did not work on this computer."})

    def test_a_failing_embedding_model_is_not_blamed_on_the_vision_model(self):
        settings, problems = self.run_it("embedding")
        self.assertIsNone(settings)
        self.assertEqual(problems, {"e:1b": "did not work on this computer."})

    def test_the_failing_model_and_its_fixed_copy_are_removed_and_the_others_stay(self):
        self.run_it("vlm")
        self.assertEqual(sorted(name for name in self.server.models if not name.startswith("imagent-pin/")), ["e:1b", "t:1b"])
        self.assertFalse(any(name.startswith("imagent-pin/v") for name in self.server.models))
        self.assertEqual(len(self.server.deleted), 2)  # the model and its copy
        self.assertTrue(any(name.startswith("imagent-pin/e") for name in self.server.models))

    def test_the_record_the_uninstaller_uses_forgets_what_was_removed(self):
        self.run_it("vlm")
        record = self.record()
        self.assertNotIn("v:1b", record["ollama_models"])
        self.assertIn("e:1b", record["ollama_models"])
        self.assertFalse(any(name.startswith("imagent-pin/v") for name in record["pinned_models"]))
        self.assertTrue(any(name.startswith("imagent-pin/e") for name in record["pinned_models"]))

    def test_a_model_that_was_on_the_computer_before_is_never_removed_only_the_copy_made_for_it(self):
        self.server = FakeOllama(installed=["v:1b"])
        self.run_it("vlm")
        self.assertIn("v:1b", self.server.models)
        self.assertEqual(len(self.server.deleted), 1)
        self.assertTrue(self.server.deleted[0].startswith("imagent-pin/v"))

    def test_the_models_that_work_stay_even_when_one_serves_two_roles(self):
        self.run_it("embedding", vlm="v:1b", embedding="e:1b", text="v:1b")  # the vision model also serves as the text model
        self.assertIn("v:1b", self.server.models)
        self.assertNotIn("e:1b", self.server.models)

    def test_a_model_that_cannot_be_removed_is_said_so_and_does_not_stop_setup(self):
        self.server.delete = mock.Mock(side_effect=RuntimeError("busy"))
        settings, problems = self.run_it("vlm")
        self.assertIsNone(settings)
        self.assertEqual(list(problems), ["v:1b"])
        self.assertIn("v:1b", self.record()["ollama_models"])  # still there, so still on the uninstaller's list

    def test_a_computer_that_manages_every_model_removes_nothing(self):
        with mock.patch.object(setup, "measure_computer", return_value=({**DEVICE}, None)):
            settings, problems = setup.download_and_verify("http://localhost:11434", "v:1b", "e:1b", "t:1b")
        self.assertEqual(problems, {})
        self.assertEqual(settings["device"], DEVICE)
        self.assertEqual(self.server.deleted, [])


class WhenANewSetOfModelsIsConfirmedTests(IsolatedHome):
    """A new set replaces an earlier try: what Imagent installed for the earlier try and the new set does not use is removed first."""

    def setUp(self):
        super().setUp()
        self.server = FakeOllama()
        patchers = (mock.patch.object(setup, "ollama_client", side_effect=lambda host: contextlib.nullcontext(self.server)),
                    mock.patch.object(setup, "_pull_with_progress", side_effect=lambda client, name: client.pull(name)),
                    mock.patch.object(setup, "say"))
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_it(self, failing):
        """An earlier try: the vision model does not run on this computer, so it is removed and the others stay."""
        measure = lambda client, vlm_model, embedding_model: (None, {vlm_model: "did not work on this computer."})
        with mock.patch.object(setup, "measure_computer", side_effect=measure):
            return setup.download_and_verify("http://localhost:11434", "v:1b", "e:1b", "t:1b")

    def record(self):
        return config.load_install_record()

    def confirm(self, vlm, embedding, text, server=None):
        if server is not None:
            self.server = server
        with mock.patch.object(setup, "measure_computer", return_value=({**DEVICE}, None)):
            return setup.download_and_verify("http://localhost:11434", vlm, embedding, text)

    def test_an_embedding_model_that_worked_before_is_removed_when_the_new_set_has_another(self):
        self.run_it("vlm")  # v:1b fails and goes; e:1b and t:1b stay
        settings, _ = self.confirm("v2:1b", "e2:1b", "t:1b")
        self.assertIsNotNone(settings)
        self.assertEqual(sorted(name for name in self.server.models if not name.startswith("imagent-pin/")), ["e2:1b", "t:1b", "v2:1b"])
        self.assertEqual(sum(name.startswith("imagent-pin/e") for name in self.server.models), 1)  # only the copy of e2:1b is left
        record = self.record()
        self.assertNotIn("e:1b", record["ollama_models"])
        self.assertNotIn("e:1b", record["pinned_models"].values())

    def test_the_old_models_go_before_the_new_ones_are_downloaded(self):
        self.run_it("vlm")
        order = []
        self.server.delete = lambda name, original=self.server.delete: (order.append("delete"), original(name))[1]
        self.server.pull = lambda name, stream=True, original=self.server.pull: (order.append("pull"), original(name, stream))[1]
        self.confirm("v2:1b", "e2:1b", "t:1b")
        self.assertLess(order.index("delete"), order.index("pull"))

    def test_a_model_that_is_in_the_new_set_too_stays_and_is_not_downloaded_again(self):
        self.run_it("vlm")
        pulled = []
        self.server.pull = lambda name, stream=True, original=self.server.pull: (pulled.append(name), original(name, stream))[1]
        self.confirm("v2:1b", "e:1b", "t:1b")
        self.assertEqual(pulled, ["v2:1b"])
        self.assertIn("e:1b", self.server.models)
        self.assertTrue(any(name.startswith("imagent-pin/e") for name in self.server.models))
        self.assertIn("e:1b", self.record()["ollama_models"])

    def test_a_model_that_was_on_the_computer_before_is_never_removed(self):
        self.server = FakeOllama(installed=["e:1b"])  # not downloaded by Imagent
        self.run_it("vlm")
        self.confirm("v2:1b", "e2:1b", "t:1b")
        self.assertIn("e:1b", self.server.models)

    def test_the_first_set_removes_nothing(self):
        self.confirm("v:1b", "e:1b", "t:1b")
        self.assertEqual(self.server.deleted, [])

    def test_a_model_that_cannot_be_removed_is_said_so_and_the_download_goes_on(self):
        self.run_it("vlm")
        self.server.delete = mock.Mock(side_effect=RuntimeError("busy"))
        settings, _ = self.confirm("v2:1b", "e2:1b", "t:1b")
        self.assertIsNotNone(settings)
        self.assertIn("e:1b", self.record()["ollama_models"])  # still on the uninstaller's list


class ChoosingAgainAfterAFailureTests(IsolatedHome):
    def test_the_next_prompt_knows_every_model_that_failed_and_only_the_failed_row_is_asked_again(self):
        asked = []

        def ask(vlm, embedding, text, failed):
            asked.append((vlm, embedding, text, dict(failed)))
            return {1: ("v:70b", "e:1b", "t:1b"), 2: ("v:1b", "e:1b", "t:1b"), 3: ("v:1b", "e:2b", "t:1b")}[len(asked)]

        outcomes = iter([(None, {"v:70b": "did not work."}), (None, {"e:1b": "did not work either."}), ({"vlm_model": "v:1b"}, {})])
        with mock.patch.object(setup, "ask_models", side_effect=ask), \
                mock.patch.object(setup, "review_models", return_value=(True, set())), \
                mock.patch.object(setup, "download_and_verify", side_effect=lambda *args: next(outcomes)), \
                mock.patch.object(setup, "step"), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ensure_ollama_installed"):
            settings, host = setup.choose_models("http://localhost:11434")
        self.assertEqual(settings, {"vlm_model": "v:1b"})
        self.assertEqual(asked[0], ("", "", "", {}))
        self.assertEqual(asked[1], ("", "e:1b", "t:1b", {"v:70b": "did not work."}))  # the vision model's row is cleared
        self.assertEqual(asked[2], ("v:1b", "", "t:1b", {"v:70b": "did not work.", "e:1b": "did not work either."}))


class ResumingSetupTests(IsolatedHome):
    """Setup that stopped part way shows the confirmed names again; it still asks, and never downloads by itself."""

    def choose(self, ask_returns, review=(True, set()), outcome=({"vlm_model": "v:1b"}, {})):
        self.asked = []

        def ask(vlm, embedding, text, failed):
            self.asked.append((vlm, embedding, text))
            return ask_returns

        patches = [mock.patch.object(setup, "ask_models", side_effect=ask),
                   mock.patch.object(setup, "review_models", return_value=review),
                   mock.patch.object(setup, "download_and_verify", return_value=outcome),
                   mock.patch.object(setup, "step"), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ensure_ollama_installed")]
        mocks = []
        for patcher in patches:
            mocks.append(patcher.start())
            self.addCleanup(patcher.stop)
        self.review, self.download = mocks[1], mocks[2]
        return setup.choose_models("http://localhost:11434")

    def test_the_names_are_kept_once_the_user_confirms_them_and_before_the_download(self):
        seen = []
        with mock.patch.object(setup, "download_and_verify", side_effect=lambda *a: seen.append(config.load_config()) or (None, {})):
            with mock.patch.object(setup, "ask_models", side_effect=[("v:1b", "e:1b", "t:1b"), KeyboardInterrupt]), \
                    mock.patch.object(setup, "review_models", return_value=(True, set())), \
                    mock.patch.object(setup, "step"), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ensure_ollama_installed"):
                with self.assertRaises(KeyboardInterrupt):
                    setup.choose_models("http://localhost:11434")
        self.assertEqual(seen[0]["pending_models"], {"vlm": "v:1b", "embedding": "e:1b", "text": "t:1b"})

    def test_ollama_is_chosen_after_the_models_are_confirmed_and_before_they_are_downloaded(self):
        order = []
        with mock.patch.object(setup, "ask_models", return_value=("v:1b", "e:1b", "t:1b")), \
                mock.patch.object(setup, "review_models", side_effect=lambda *a: order.append("review") or (True, set())), \
                mock.patch.object(setup, "ensure_ollama_installed", side_effect=lambda **kw: order.append(("ollama", kw["models"]))), \
                mock.patch.object(setup, "download_and_verify", side_effect=lambda *a: order.append("download") or ({"vlm_model": "v:1b"}, {})), \
                mock.patch.object(setup, "step"), mock.patch.object(setup, "say"):
            setup.choose_models("http://localhost:11434")
        self.assertEqual(order, ["review", ("ollama", ("v:1b", "e:1b", "t:1b")), "download"])

    def test_the_next_run_fills_in_the_names_and_still_asks_for_confirmation(self):
        config.save_config({"ollama_host": "http://localhost:11434",
                            "pending_models": {"vlm": "v:1b", "embedding": "e:1b", "text": "t:1b"}})
        self.choose(("v:1b", "e:1b", "t:1b"))
        self.assertEqual(self.asked, [("v:1b", "e:1b", "t:1b")])
        self.review.assert_called_once()  # the confirmation menu is still shown, and only after it is anything downloaded
        self.download.assert_called_once_with("http://localhost:11434", "v:1b", "e:1b", "t:1b")

    def test_names_that_were_not_found_or_did_not_work_are_not_shown_again(self):
        config.save_config({"pending_models": {"vlm": "v:1b", "embedding": "e:1b", "text": "t:1b"}})
        with mock.patch.object(setup, "ask_models", side_effect=[("v:1b", "e:1b", "t:1b"), ("v:1b", "e2:1b", "t:1b"), KeyboardInterrupt]), \
                mock.patch.object(setup, "review_models", side_effect=[(False, {"e:1b"}), (True, set())]), \
                mock.patch.object(setup, "download_and_verify", return_value=(None, {"t:1b": "did not work."})), \
                mock.patch.object(setup, "step"), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ensure_ollama_installed"):
            with self.assertRaises(KeyboardInterrupt):
                setup.choose_models("http://localhost:11434")
        self.assertEqual(config.load_config()["pending_models"], {"vlm": "v:1b", "embedding": "e2:1b", "text": ""})

    def test_a_broken_saved_value_is_ignored(self):
        config.save_config({"pending_models": ["v:1b"]})
        self.assertEqual(setup._load_pending_models(), ("", "", ""))
        config.save_config({"pending_models": {"vlm": 3, "embedding": " e:1b ", "text": None}})
        self.assertEqual(setup._load_pending_models(), ("", "e:1b", ""))

    def test_other_settings_in_config_json_are_kept(self):
        config.save_config({"ollama_host": "http://localhost:11434"})
        setup._store_pending_models("v:1b", "e:1b", "t:1b")
        setup._store_pending_models("", "", "")
        self.assertEqual(config.load_config(), {"ollama_host": "http://localhost:11434"})


class MeasureAgainFailureTests(IsolatedHome):
    def test_the_message_names_the_model_that_failed_and_not_always_the_vision_model(self):
        conn = self.connect()
        client = SimpleNamespace(list=lambda: SimpleNamespace(models=[SimpleNamespace(model="vlm", digest="d1")]))
        with mock.patch.object(setup, "ollama_client", return_value=contextlib.nullcontext(client)), \
                mock.patch.object(setup, "measure_computer", return_value=(None, {"emb": "did not work on this computer."})):
            with self.assertRaises(SystemExit) as raised:
                setup.measure_again_if_needed({"vlm_model": "vlm", "embedding_model": "emb"}, "http://localhost:11434")
        self.assertIn("'emb' did not work on this computer.", str(raised.exception))
        self.assertIsNone(get_device_settings(conn))


class MeasureComputerTests(unittest.TestCase):
    def test_the_model_that_cannot_run_is_the_one_named(self):
        from imagent.vlm.calibration import NotPossible
        with mock.patch("imagent.vlm.calibration.calibrate", side_effect=NotPossible("did not work.", "emb")), mock.patch.object(setup, "say"):
            self.assertEqual(setup.measure_computer(object(), "vlm", "emb"), (None, {"emb": "did not work."}))

    def test_trouble_without_a_named_model_is_put_on_the_vision_model(self):
        with mock.patch("imagent.vlm.calibration.calibrate", side_effect=RuntimeError("boom")), mock.patch.object(setup, "say"):
            device, problems = setup.measure_computer(object(), "vlm", "emb")
        self.assertIsNone(device)
        self.assertEqual(list(problems), ["vlm"])
        self.assertIn("RuntimeError: boom", problems["vlm"])


class AskAboutMemoryTests(unittest.TestCase):
    """The question when the vision model runs out of memory during measuring."""

    def run_it(self, answer):
        asked = []
        with mock.patch.object(setup, "say") as said, mock.patch.object(setup, "ask", side_effect=lambda q: asked.append(q) or answer), \
                mock.patch("imagent.os_specific.memory.top_memory_users", return_value=[("Google Chrome", 3_000_000_000), ("Slack", 800_000_000)]):
            result = setup._ask_about_memory(1536, 4_000_000_000, 2_500_000_000)
        return result, "\n".join(call.args[0] for call in said.call_args_list if call.args)

    def test_the_free_memory_and_the_programs_using_the_most_are_shown(self):
        _, shown = self.run_it("again")
        self.assertIn("1536 pixels", shown)
        self.assertIn("Free memory now: 2.5 GB", shown)
        self.assertIn("The model: 4.0 GB", shown)
        self.assertIn("3.0 GB  Google Chrome", shown)
        self.assertIn("0.8 GB  Slack", shown)

    def test_trying_again_and_going_on_with_smaller_pictures_are_told_apart(self):
        self.assertTrue(self.run_it("again")[0])
        self.assertFalse(self.run_it("smaller")[0])

    def test_stopping_ends_setup_and_says_to_close_programs(self):
        with self.assertRaises(SystemExit) as raised:
            self.run_it("stop")
        self.assertIn("Close programs you do not need", str(raised.exception))

    def test_measuring_the_computer_asks_this_question_when_memory_runs_out(self):
        with mock.patch("imagent.vlm.calibration.calibrate", return_value=DEVICE) as calibrate, mock.patch.object(setup, "say"):
            setup.measure_computer(object(), "vlm", "emb")
        with mock.patch.object(setup, "_ask_about_memory", return_value=True) as ask:
            self.assertTrue(calibrate.call_args.kwargs["on_out_of_memory"](1536, 4_000_000_000, 2_500_000_000))
        ask.assert_called_once_with(1536, 4_000_000_000, 2_500_000_000)


class TestPicturesAreRemovedTests(IsolatedHome):
    def _run(self, **patches):
        from imagent.image_processing import sample_pictures
        def unpack(folder, *args):
            folder.mkdir(parents=True)
            (folder / "a.jpg").write_bytes(b"x")
        with mock.patch.object(sample_pictures, "unpack", side_effect=patches.get("unpack", unpack)), \
                mock.patch.object(sample_pictures, "make_extremes", return_value={}), \
                mock.patch.object(sample_pictures, "check_pictures", return_value={"read": 1}), \
                contextlib.redirect_stdout(io.StringIO()):
            setup.check_test_pictures()

    def test_the_test_pictures_are_deleted_after_the_check(self):
        self._run()
        self.assertFalse((self.home / "test_pictures").exists())

    def test_they_are_deleted_when_the_check_fails_too(self):
        def broken(folder, *args):
            folder.mkdir(parents=True)
            (folder / "a.jpg").write_bytes(b"x")
            raise OSError("disk full")
        self._run(unpack=broken)
        self.assertFalse((self.home / "test_pictures").exists())


class FreeDiskSpaceUnitTests(unittest.TestCase):
    def test_the_free_space_is_shown_in_the_unit_the_download_size_uses(self):
        usage = SimpleNamespace(free=366_900_000_000)
        with mock.patch.object(setup.shutil, "disk_usage", return_value=usage):
            self.assertIn("Free disk space: 366.9 GB", setup.system_details())


class KeepDeletedQuestionTests(IsolatedHome):
    """The question at the end of setup: how many deleted pictures Imagent remembers."""

    def answers(self, *given):
        """Answer the questions in turn; ``questions`` collects what was asked (the question objects are built, not shown)."""
        self.questions = []

        def ask(question):
            self.questions.append(question)
            return given[len(self.questions) - 1]

        patcher = mock.patch.object(setup, "ask", side_effect=ask)
        patcher.start()
        self.addCleanup(patcher.stop)
        output = mock.patch.object(setup, "say")
        self.said = output.start()
        self.addCleanup(output.stop)
        step = mock.patch.object(setup, "step")
        step.start()
        self.addCleanup(step.stop)

    def stored(self):
        conn = self.connect()
        try:
            return get_keep_deleted(conn)
        finally:
            conn.close()

    def test_the_choices_are_the_offered_numbers_with_none_among_them_and_nothing_is_typed(self):
        self.answers(500)
        self.assertEqual(setup.ask_keep_deleted(), 500)
        self.assertEqual(setup.KEEP_DELETED_CHOICES, (0, 100, 500, 1000, 2000))
        self.assertEqual(len(self.questions), 1)  # one menu; no second question for a typed number

    def test_the_explanation_says_why_remembering_helps(self):
        self.answers(100)
        setup.ask_keep_deleted()
        text = " ".join(call.args[0] for call in self.said.call_args_list)
        self.assertIn("does not have to analyse them again", text)
        self.assertEqual(self.said.call_count, 1)

    def test_the_answer_is_stored(self):
        self.answers(2000)
        setup.choose_keep_deleted()
        self.assertEqual(self.stored(), 2000)

    def test_an_answer_given_before_is_kept_and_not_asked_again(self):
        self.answers(2000)
        setup.choose_keep_deleted()
        self.answers()  # nothing is asked the second time
        setup.choose_keep_deleted()
        self.assertEqual((self.stored(), len(self.questions)), (2000, 0))

    def test_zero_is_stored_as_remembering_none(self):
        self.answers(0)
        setup.choose_keep_deleted()
        self.assertEqual(self.stored(), 0)


SCRIPT = b"#!/bin/sh\necho 'ollama version is 0.40.17'\n"  # stands in for the program: it runs and says its version
BROKEN = b"#!/bin/sh\nexit 1\n"


def _tar(path: Path, entries, mode="w:gz") -> None:
    """A tar archive of ``entries``: (name, content or None for a folder, file mode) or (name, "link", target)."""
    with tarfile.open(path, mode) as bundle:
        for name, content, extra in entries:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type, info.mode = tarfile.DIRTYPE, 0o755
                bundle.addfile(info)
            elif content == "link":
                info.type, info.linkname = tarfile.SYMTYPE, extra
                bundle.addfile(info)
            else:
                info.size, info.mode = len(content), extra
                bundle.addfile(info, io.BytesIO(content))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class InstallOllamaTests(IsolatedHome):
    """Ollama's own build is downloaded (here from file:// addresses, so no network is used), checked, unpacked and tried."""

    def install(self, archive: Path, sha=None, extras=None, more=(), manifest_sha=None, listed=True, wrong=()):
        """Install ``archive`` (and the ``more`` archives as its extras) from a release folder with a sha256sum.txt of its own."""
        prefix = next(archive.name[:-len(ending)] for ending in config.OLLAMA_ARCHIVE_ENDINGS if archive.name.endswith(ending))
        lines = [f"{'0' * 64 if file.name in wrong else (sha if file == archive and sha else _sha256(file))}  ./{file.name}"
                 for file in (archive, *more) if listed or file != archive]
        manifest = self.work / config.OLLAMA_MANIFEST
        manifest.write_text("\n".join(lines) + "\n")
        patches = (mock.patch.object(config, "OLLAMA_RELEASE_URL", self.work.as_uri() + "/{file}"),
                   mock.patch.object(config, "OLLAMA_MANIFEST_SHA256", manifest_sha or _sha256(manifest)),
                   mock.patch.object(config, "ollama_build_prefix", return_value=prefix),
                   mock.patch.object(setup, "_ollama_extras", return_value=extras or {}),
                   mock.patch.object(setup, "say"), contextlib.redirect_stdout(io.StringIO()))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            setup.install_ollama()

    def failure(self, archive: Path, **kwargs) -> str:
        with self.assertRaises(SystemExit) as raised:
            self.install(archive, **kwargs)
        return str(raised.exception.code)

    def leftovers(self):
        return sorted(path.name for path in config.OLLAMA_DIR.iterdir()) if config.OLLAMA_DIR.exists() else []

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_a_macos_style_archive_installs_a_program_that_runs_and_is_recorded(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755), ("libggml.0.dylib", b"lib", 0o644), ("libggml.dylib", "link", "libggml.0.dylib")])
        self.install(archive)
        self.assertEqual(config.private_ollama_binary(), str(config.OLLAMA_DIR / "program" / "ollama"))
        self.assertEqual(setup._ollama_command_version(config.private_ollama_binary()), (0, 40, 17))
        self.assertTrue((config.OLLAMA_DIR / "program" / "libggml.dylib").is_symlink())
        self.assertEqual(self.leftovers(), ["imagent-tool.json", "models", "program"])  # the download and the half-unpacked folder are gone
        self.assertEqual([(tool["name"], tool["version"]) for tool in config.installed_tools()], [("Ollama", config.OLLAMA_VERSION)])

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_a_linux_style_zstd_archive_installs_into_bin(self):
        import zstandard
        plain = self.work / "plain.tar"
        _tar(plain, [("bin/", None, 0), ("bin/ollama", SCRIPT, 0o755), ("lib/ollama/", None, 0), ("lib/ollama/libx.so", b"x", 0o644)], mode="w")
        archive = self.work / "ollama-linux-amd64.tar.zst"
        archive.write_bytes(zstandard.ZstdCompressor().compress(plain.read_bytes()))
        self.install(archive)
        self.assertEqual(config.private_ollama_binary(), str(config.OLLAMA_DIR / "program" / "bin" / "ollama"))
        self.assertTrue((config.OLLAMA_DIR / "program" / "lib" / "ollama" / "libx.so").exists())

    def test_a_windows_style_zip_installs_ollama_exe(self):
        archive = self.work / "ollama-windows-amd64.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("ollama.exe", b"exe")
            bundle.writestr("lib/ollama/libx.dll", b"dll")
        with mock.patch.object(config.platform, "system", return_value="Windows"), \
                mock.patch.object(setup.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            self.install(archive)
            self.assertEqual(config.private_ollama_binary(), str(config.OLLAMA_DIR / "program" / "ollama.exe"))

    def test_a_download_that_is_not_the_published_file_installs_nothing(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        message = self.failure(archive, sha="0" * 64)
        self.assertIn("checksum", message)
        self.assertIn("https://ollama.com/download", message)  # and how to do it by hand
        self.assertEqual(self.leftovers(), [])
        self.assertIsNone(config.private_ollama_binary())

    def test_an_entry_that_would_leave_the_folder_is_refused(self):
        outside = self.work / "outside.txt"
        for entries in ([("../outside.txt", b"bad", 0o644)], [("ollama", "link", "/etc/passwd")], [("a", "link", "../../outside.txt")]):
            archive = self.work / "ollama-darwin.tgz"
            _tar(archive, entries)
            self.assertIn("unsafe entry", self.failure(archive))
            self.assertFalse(outside.exists())
            self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_a_program_that_does_not_run_is_removed_again(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", BROKEN, 0o755)])
        self.assertIn("does not run", self.failure(archive))
        self.assertEqual(self.leftovers(), [])

    def test_an_archive_without_the_program_is_refused(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("readme.txt", b"hi", 0o644)])
        self.assertIn("does not contain", self.failure(archive))
        self.assertEqual(self.leftovers(), [])

    def test_too_little_free_disk_space_stops_before_downloading_it_all(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        with mock.patch.object(setup.shutil, "disk_usage", return_value=SimpleNamespace(free=10)):
            message = self.failure(archive)
        self.assertIn("not enough free disk space", message)
        self.assertEqual(self.leftovers(), [])

    def test_a_computer_with_no_build_is_told_to_install_it_by_hand(self):
        with mock.patch.object(config, "ollama_build_prefix", return_value=None), self.assertRaises(SystemExit) as raised:
            setup.install_ollama()
        self.assertIn("https://ollama.com/download", str(raised.exception.code))

    def test_a_list_of_files_that_is_not_the_pinned_one_installs_nothing(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        message = self.failure(archive, manifest_sha="0" * 64)
        self.assertIn("list of Ollama's files", message)
        self.assertEqual(self.leftovers(), [])

    def test_a_release_that_does_not_list_the_build_for_this_computer_installs_nothing(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        other = self.work / "ollama-windows-amd64.zip"
        other.write_bytes(b"x")
        message = self.failure(archive, more=(other,), listed=False)
        self.assertIn("has no build for this computer", message)
        self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_the_extra_file_for_the_gpu_is_unpacked_over_the_build(self):
        import zstandard
        build, extra = self.work / "ollama-linux-amd64.tar.zst", self.work / "ollama-linux-amd64-rocm.tar.zst"
        for archive, entries in ((build, [("bin/", None, 0), ("bin/ollama", SCRIPT, 0o755), ("lib/ollama/libx.so", b"x", 0o644)]),
                                 (extra, [("lib/ollama/rocm/librocm.so", b"amd", 0o644)])):
            plain = self.work / "plain.tar"
            _tar(plain, entries, mode="w")
            archive.write_bytes(zstandard.ZstdCompressor().compress(plain.read_bytes()))
        self.install(build, extras={"rocm": "an AMD GPU"}, more=(extra,))
        program = config.OLLAMA_DIR / "program"
        self.assertEqual(setup._ollama_command_version(config.private_ollama_binary()), (0, 40, 17))
        self.assertEqual((program / "lib" / "ollama" / "libx.so").read_bytes(), b"x")  # the build is still there
        self.assertEqual((program / "lib" / "ollama" / "rocm" / "librocm.so").read_bytes(), b"amd")
        self.assertEqual(self.leftovers(), ["imagent-tool.json", "models", "program"])  # neither download is left

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_an_extra_file_that_is_not_the_published_one_installs_nothing(self):
        build, extra = self.work / "ollama-darwin.tgz", self.work / "ollama-darwin-rocm.tgz"
        _tar(build, [("ollama", SCRIPT, 0o755)])
        _tar(extra, [("rocm", b"amd", 0o644)])
        message = self.failure(build, extras={"rocm": "an AMD GPU"}, more=(extra,), wrong=(extra.name,))
        self.assertIn("checksum", message)
        self.assertEqual(self.leftovers(), [])  # the good build that was already unpacked is not left half-installed
        self.assertIsNone(config.private_ollama_binary())

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_an_extra_file_the_release_lacks_is_skipped_and_the_build_still_installs(self):
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        self.install(archive, extras={"rocm": "an AMD GPU"})
        self.assertIsNotNone(config.private_ollama_binary())

    @unittest.skipIf(sys.platform == "win32", "the stand-in program is a shell script")
    def test_installing_again_keeps_the_models_and_clears_what_an_earlier_try_left(self):
        (config.OLLAMA_DIR / "models").mkdir(parents=True)
        (config.OLLAMA_DIR / "models" / "blob").write_bytes(b"weights")
        (config.OLLAMA_DIR / "program.partial").mkdir()
        (config.OLLAMA_DIR / "program.partial" / "junk").write_bytes(b"x")
        archive = self.work / "ollama-darwin.tgz"
        _tar(archive, [("ollama", SCRIPT, 0o755)])
        self.install(archive)
        self.assertEqual((config.OLLAMA_DIR / "models" / "blob").read_bytes(), b"weights")
        self.assertFalse((config.OLLAMA_DIR / "program.partial").exists())


class OllamaExtrasTests(IsolatedHome):
    """Which extra Ollama files a computer's GPU needs: AMD and Jetson yes, NVIDIA and Mac no."""

    def extras(self, system="Linux", nvidia=False, vendors=(), tegra=None, powershell=""):
        cards = self.work / "drm"
        for number, vendor in enumerate(vendors):
            (cards / f"card{number}" / "device").mkdir(parents=True, exist_ok=True)
            (cards / f"card{number}" / "device" / "vendor").write_text(vendor + "\n")
        release = self.work / "nv_tegra_release"
        if tegra is not None:
            release.write_text(f"# {tegra} (release), REVISION: 3.1\n")
        with mock.patch.object(setup.platform, "system", return_value=system), mock.patch.object(setup, "DRM_DIR", cards), \
                mock.patch.object(setup, "TEGRA_RELEASE", release), \
                mock.patch.object(setup.shutil, "which", return_value="/usr/bin/nvidia-smi" if nvidia else None), \
                mock.patch.object(setup, "_run", side_effect=lambda cmd: "GPU 0: NVIDIA" if cmd[0] == "nvidia-smi" else powershell):
            return setup._ollama_extras()

    def test_an_amd_gpu_gets_the_rocm_files_on_linux_and_windows(self):
        self.assertEqual(list(self.extras(vendors=("0x1002",))), ["rocm"])
        self.assertEqual(list(self.extras("Windows", powershell="AMD Radeon RX 7800 XT")), ["rocm"])

    def test_an_nvidia_gpu_or_no_gpu_gets_no_extra_files(self):
        self.assertEqual(self.extras(vendors=("0x10de",)), {})
        self.assertEqual(self.extras(nvidia=True, vendors=("0x10de",)), {})
        self.assertEqual(self.extras(), {})
        self.assertEqual(self.extras("Windows", powershell="NVIDIA GeForce RTX 4090"), {})

    def test_when_both_are_there_the_nvidia_one_is_used_so_nothing_extra_is_installed(self):
        self.assertEqual(self.extras(nvidia=True, vendors=("0x1002", "0x10de")), {})

    def test_a_jetson_board_gets_the_files_of_its_jetpack(self):
        self.assertEqual(list(self.extras(tegra="R36")), ["jetpack6"])
        self.assertEqual(list(self.extras(tegra="R35")), ["jetpack5"])
        self.assertEqual(self.extras(tegra="R34"), {})  # a JetPack Ollama has no files for

    def test_a_mac_needs_none(self):
        self.assertEqual(self.extras("Darwin", vendors=("0x1002",)), {})


class DownloadProgressTests(IsolatedHome):
    def test_what_arrived_is_summed_into_the_checksum(self):
        source = self.work / "file.bin"
        source.write_bytes(b"abc" * 1000)
        target = self.work / "copy.bin"
        with contextlib.redirect_stdout(io.StringIO()):
            digest = setup._download_file(source.as_uri(), target)
        self.assertEqual(digest, _sha256(source))
        self.assertEqual(target.read_bytes(), source.read_bytes())


SYSTEM_HOST = "http://localhost:11434"


class MovingToImagentsOwnOllamaTests(IsolatedHome):
    """The user's Ollama is used first. When it is too old for a model, nothing of Imagent's stays in it, and everything is
    downloaded again with Imagent's own copy of Ollama."""

    def setUp(self):
        super().setUp()
        self.servers = {SYSTEM_HOST: FakeOllama(installed=["t:1b"]), config.PRIVATE_OLLAMA_HOST: FakeOllama()}  # t:1b: the user had it
        self.versions = {SYSTEM_HOST: (0, 30, 0), config.PRIVATE_OLLAMA_HOST: (0, 40, 17)}
        self.requires = {}
        self.install = mock.Mock()
        patchers = (mock.patch.object(setup, "ollama_client", side_effect=lambda host: contextlib.nullcontext(self.servers[host])),
                    mock.patch.object(setup, "_pull_with_progress", side_effect=lambda client, name: client.pull(name)),
                    mock.patch.object(setup, "say"),
                    mock.patch.object(setup, "install_ollama", self.install),
                    mock.patch("imagent.vlm.client.server_version", side_effect=lambda host: self.versions[host]),
                    mock.patch.object(setup, "fetch_model_requires", side_effect=lambda name: self.requires.get(name)),
                    mock.patch.object(setup, "measure_computer", return_value=({**DEVICE}, None)))
        self.say = patchers[2].start()
        for patcher in patchers[:2] + patchers[3:]:
            patcher.start()
        for patcher in patchers:
            self.addCleanup(patcher.stop)
        config.save_config({"ollama_runtime": "system"})
        self.system, self.private = self.servers[SYSTEM_HOST], self.servers[config.PRIVATE_OLLAMA_HOST]

    def run_setup(self, host=SYSTEM_HOST):
        return setup.download_and_verify(host, "v:1b", "e:1b", "t:1b")

    def refuse_on_system(self, name, text="The model you are attempting to pull requires a newer version of Ollama."):
        real = self.system.pull

        def pull(model, stream=True):
            if model == name:
                raise ResponseError(text, 412)
            return real(model, stream=stream)
        self.system.pull = pull

    def models(self, server):
        return sorted(name for name in server.models if not name.startswith("imagent-pin/"))

    def test_a_model_that_asks_for_a_newer_ollama_is_known_before_anything_is_downloaded(self):
        self.requires = {"v:1b": (0, 32, 12), "e:1b": (0, 30, 0)}
        settings, problems = self.run_setup()
        self.assertEqual(problems, {})
        self.assertIsNotNone(settings)
        self.assertEqual(self.models(self.system), ["t:1b"])  # not a model was downloaded into it, and not one was removed
        self.assertEqual(self.system.deleted, [])
        self.assertEqual(self.models(self.private), ["e:1b", "t:1b", "v:1b"])
        self.install.assert_called_once_with()

    def test_the_choice_is_kept_so_that_everything_after_setup_uses_imagents_own_ollama(self):
        self.requires = {"v:1b": (0, 32, 12)}
        self.run_setup()
        self.assertEqual((config.ollama_runtime(), config.load_config()["ollama_host"]), ("private", config.PRIVATE_OLLAMA_HOST))

    def test_an_ollama_that_is_new_enough_is_used_as_it_is(self):
        self.requires = {"v:1b": (0, 30, 0)}
        settings, problems = self.run_setup()
        self.assertEqual(problems, {})
        self.assertIsNotNone(settings)
        self.assertEqual(self.models(self.system), ["e:1b", "t:1b", "v:1b"])
        self.assertEqual(self.models(self.private), [])
        self.install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_the_newest_of_the_versions_asked_for_decides_and_a_model_the_user_had_is_not_asked_about(self):
        self.requires = {"v:1b": (0, 31, 0), "e:1b": (0, 35, 2), "t:1b": (9, 9, 9)}  # t:1b is on the user's Ollama already
        with self.assertRaises(setup.NeedsNewerOllama) as raised:
            setup._check_models_can_be_pulled(self.system, SYSTEM_HOST, ["v:1b", "e:1b", "t:1b"])
        self.assertEqual((raised.exception.model, raised.exception.requires), ("e:1b", (0, 35, 2)))

    def test_nothing_is_decided_when_the_version_cannot_be_told(self):
        self.versions[SYSTEM_HOST] = None  # a development build, or a server that does not answer
        self.requires = {"v:1b": (9, 0, 0)}
        setup._check_models_can_be_pulled(self.system, SYSTEM_HOST, ["v:1b", "e:1b", "t:1b"])

    def test_a_refused_download_takes_back_only_what_imagent_put_in_the_users_ollama(self):
        self.refuse_on_system("e:1b")  # nothing said it beforehand: the registry refuses it at the second model
        settings, problems = self.run_setup()
        self.assertEqual(problems, {})
        self.assertEqual(self.models(self.system), ["t:1b"])  # v:1b came and went; t:1b was the user's
        self.assertEqual(sorted(name for name in self.system.deleted if not name.startswith("imagent-pin/")), ["v:1b"])
        self.assertNotIn("t:1b", self.system.deleted)
        self.assertEqual(self.models(self.private), ["e:1b", "t:1b", "v:1b"])
        self.assertIsNotNone(settings)

    def test_what_the_uninstaller_will_remove_is_what_imagent_put_where_it_lives_now(self):
        self.refuse_on_system("e:1b")
        self.run_setup()
        record = config.load_install_record()
        self.assertEqual(sorted(name for name in record["ollama_models"] if not name.startswith("imagent-pin/")), ["e:1b", "t:1b", "v:1b"])
        self.assertTrue(all(name in self.private.models for name in record["ollama_models"]))  # none is left on the list for the user's Ollama

    def test_the_programs_own_refusal_is_known_too(self):
        self.refuse_on_system("v:1b", "model requires ollama version v0.32.12 or newer (current version is v0.30.0)")
        settings, problems = self.run_setup()
        self.assertIsNotNone(settings)
        self.assertEqual(self.models(self.system), ["t:1b"])
        self.install.assert_called_once_with()

    def test_an_ollama_too_old_to_say_what_a_model_can_do_is_too_old(self):
        self.system.show = lambda name: SimpleNamespace(capabilities=None)
        settings, problems = self.run_setup()
        self.assertIsNotNone(settings)
        self.assertEqual(self.models(self.system), ["t:1b"])
        self.assertEqual(self.install.call_count, 1)

    def test_another_failure_to_download_is_not_blamed_on_the_ollama(self):
        self.refuse_on_system("v:1b", "no route to host")
        settings, problems = self.run_setup()
        self.assertEqual((settings, problems), (None, {}))
        self.install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_a_model_no_ollama_imagent_can_install_runs_is_the_models_problem_and_nothing_moves(self):
        self.requires = {"v:1b": (9, 0, 0)}
        settings, problems = self.run_setup()
        self.assertIsNone(settings)
        self.assertEqual(list(problems), ["v:1b"])
        self.assertIn("9.0.0", problems["v:1b"])
        self.assertIn(config.OLLAMA_VERSION, problems["v:1b"])
        self.install.assert_not_called()
        self.assertEqual(self.models(self.system), ["t:1b"])
        self.assertEqual(config.ollama_runtime(), "system")

    def test_imagents_own_ollama_that_refuses_a_model_makes_it_the_models_problem(self):
        config.save_config({"ollama_runtime": "private", "ollama_host": config.PRIVATE_OLLAMA_HOST})
        real = self.private.pull
        self.private.pull = lambda model, stream=True: (_ for _ in ()).throw(ResponseError("requires a newer version of Ollama", 412)) \
            if model == "v:1b" else real(model, stream=stream)
        settings, problems = self.run_setup(config.PRIVATE_OLLAMA_HOST)
        self.assertIsNone(settings)
        self.assertEqual(list(problems), ["v:1b"])
        self.install.assert_not_called()

    def test_when_a_model_cannot_be_taken_off_the_users_ollama_setup_stops_and_the_model_stays_on_the_list(self):
        self.refuse_on_system("e:1b")
        self.system.delete = mock.Mock(side_effect=RuntimeError("busy"))
        with self.assertRaises(SystemExit) as stopped:
            self.run_setup()
        self.assertIn("ollama rm", str(stopped.exception.code))
        self.assertIn("v:1b", config.load_install_record()["ollama_models"])  # still Imagent's to remove, so the uninstaller does
        self.install.assert_not_called()
        self.assertEqual(config.ollama_runtime(), "system")

    def test_a_computer_whose_models_were_all_the_users_leaves_the_users_ollama_exactly_as_it_was(self):
        self.servers[SYSTEM_HOST] = self.system = FakeOllama(installed=["v:1b", "e:1b", "t:1b"])
        self.requires = {"v:1b": (9, 0, 0)}  # nothing is downloaded, so what the registry says does not matter
        settings, problems = self.run_setup()
        self.assertEqual(problems, {})
        self.assertEqual(self.models(self.system), ["e:1b", "t:1b", "v:1b"])
        recorded = config.load_install_record().get("ollama_models", [])
        self.assertEqual([name for name in recorded if not name.startswith("imagent-pin/")], [])  # only the fixed copies are Imagent's

    def test_the_address_to_use_is_the_one_in_config_json_after_the_models_moved(self):
        self.requires = {"v:1b": (0, 32, 12)}
        results, real = [], setup.download_and_verify

        def download(host, *models):
            results.append(host)
            return real(host, *models)
        with mock.patch.object(setup, "ask_models", return_value=("v:1b", "e:1b", "t:1b")), \
                mock.patch.object(setup, "review_models", return_value=(True, set())), \
                mock.patch.object(setup, "step"), mock.patch.object(setup, "download_and_verify", side_effect=download):
            settings, host = setup.choose_models(SYSTEM_HOST)
        self.assertEqual(results, [SYSTEM_HOST, config.PRIVATE_OLLAMA_HOST])  # the system's first, then Imagent's own after the move
        self.assertEqual(host, config.PRIVATE_OLLAMA_HOST)  # setup saves this as the address, so every later run goes there


class WhatAModelAsksOfOllamaTests(unittest.TestCase):
    def test_versions_are_read_from_what_the_registry_and_the_program_say(self):
        self.assertEqual(setup._version_tuple("0.32.12"), (0, 32, 12))
        self.assertEqual(setup._version_tuple("v0.32.12-rc1"), (0, 32, 12))
        self.assertEqual(setup._version_tuple("model requires ollama version v0.32.12 or newer (current version is v0.30.0)"), (0, 32, 12))
        for nothing in (None, "", "latest", 5):
            self.assertIsNone(setup._version_tuple(nothing))

    def test_both_refusals_ollama_gives_are_recognised_and_other_errors_are_not(self):
        self.assertTrue(setup._too_old_message(ResponseError("pull model manifest: 412:\nThe model you are attempting to pull requires a newer version of Ollama.\n", 412)))
        self.assertTrue(setup._too_old_message(RuntimeError("model requires ollama version v0.32.12 or newer (current version is v0.30.0)")))
        self.assertFalse(setup._too_old_message(ResponseError("pull model manifest: 412: this model requires macOS", 412)))
        self.assertFalse(setup._too_old_message(ResponseError("connection refused")))

    def lookup(self, name, manifest=None, config_blob=None, error=None):
        def get(path, accept="application/json"):
            if error:
                raise error
            return manifest if "/manifests/" in path else config_blob
        with mock.patch.object(setup, "_registry_get", side_effect=get) as registry:
            return setup.fetch_model_requires(name), registry

    def test_the_version_is_read_from_the_config_of_the_models_manifest(self):
        found, registry = self.lookup("gemma3:4b", {"config": {"digest": "sha256:abc"}}, {"model_family": "gemma3", "requires": "0.30.0"})
        self.assertEqual(found, (0, 30, 0))
        self.assertEqual([call.args[0] for call in registry.call_args_list], ["library/gemma3/manifests/4b", "library/gemma3/blobs/sha256:abc"])

    def test_a_model_that_asks_for_nothing_or_cannot_be_looked_up_gives_nothing(self):
        self.assertIsNone(self.lookup("nomic-embed-text", {"config": {"digest": "sha256:abc"}}, {"model_family": "nomic-bert"})[0])
        self.assertIsNone(self.lookup("x", {"layers": []}, {})[0])
        self.assertIsNone(self.lookup("x", error=setup.RegistryUnreachable("offline"))[0])
        self.assertIsNone(self.lookup("x", error=setup.ModelNotFound())[0])
        found, registry = self.lookup("hf.co/user/model:Q4", {}, {})
        self.assertIsNone(found)
        registry.assert_not_called()  # another registry: nothing here can ask it

