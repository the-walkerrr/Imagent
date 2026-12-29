"""
imagent/os_specific/power.py — Whether the computer runs on its battery, whether it goes to sleep by itself, and keeping it awake during a long run.

macOS: ``pmset`` and ``caffeinate``, which are part of the system. Neither needs an administrator, and nothing is changed: how the computer
sleeps is the user's setting. Windows and Linux: not yet, so nothing is known there and nothing is kept awake.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from contextlib import contextmanager


def _pmset(what: str) -> str:
    """What ``pmset -g what`` says; empty when it cannot be asked."""
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.run(["/usr/bin/pmset", "-g", what], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def on_battery() -> bool:
    """True if the computer runs on its battery now; False when it is plugged in, has none, or cannot say."""
    return "drawing from 'Battery Power'" in _pmset("batt")


def sleeps_when_plugged_in() -> bool | None:
    """True if the computer goes to sleep by itself while it is plugged in; None when that cannot be told."""
    section = re.search(r"^AC Power:\n((?:[ \t].*\n?)*)", _pmset("custom"), re.MULTILINE)
    minutes = re.search(r"^\s*sleep\s+(\d+)", section.group(1), re.MULTILINE) if section else None
    return None if minutes is None else minutes.group(1) != "0"


def how_to_stay_awake() -> str:
    """Where the user turns that off, in the words of the system's own settings."""
    if "InternalBattery" in _pmset("batt"):
        return 'System Settings > Battery > Options > "Prevent automatic sleeping on power adapter when the display is off"'
    return 'System Settings > Energy > "Prevent automatic sleeping when the display is off"'


@contextmanager
def keep_awake():
    """Keep the computer from going to sleep by itself while the block runs (the display may turn off). Closing the lid still puts it to sleep."""
    process = None
    if platform.system() == "Darwin":
        try:  # -w: it ends with this program, however that ends
            process = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass
    try:
        yield
    finally:
        if process is not None:
            process.terminate()
            process.wait()
