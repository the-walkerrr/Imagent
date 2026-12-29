"""The tests never need a console: prompt_toolkit's default output is replaced by one that discards what is written.

On macOS and Linux the default output falls back to plain text when nothing is attached to a terminal, but on Windows it needs a real
console and raises NoConsoleScreenBufferError without one, as on a CI runner. Tests that give a prompt their own input and output
(``create_app_session``) are not affected: they replace this default for as long as they run.

No test may use the real data folder either. ``support.IsolatedHome`` gives each test one of its own; for the tests that do not use it, the paths are
pointed here at a folder that does not exist, so a test that forgets it finds an Imagent that was never set up.
"""

import os
import tempfile
from pathlib import Path

from prompt_toolkit.application import get_app_session
from prompt_toolkit.output import DummyOutput

get_app_session()._output = DummyOutput()  # what the session's ``output`` property hands out once it is set

from imagent import config

_nowhere = Path(tempfile.gettempdir()) / f"imagent-tests-{os.getpid()}-have-no-data-folder"
config.IMAGENT_HOME, config.DB_PATH, config.CONFIG_PATH = _nowhere, _nowhere / "imagent.db", _nowhere / "config.json"
