"""The tests never need a console: prompt_toolkit's default output is replaced by one that discards what is written.

On macOS and Linux the default output falls back to plain text when nothing is attached to a terminal, but on Windows it needs a real
console and raises NoConsoleScreenBufferError without one, as on a CI runner. Tests that give a prompt their own input and output
(``create_app_session``) are not affected: they replace this default for as long as they run.
"""

from prompt_toolkit.application import get_app_session
from prompt_toolkit.output import DummyOutput

get_app_session()._output = DummyOutput()  # what the session's ``output`` property hands out once it is set
