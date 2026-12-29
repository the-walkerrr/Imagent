"""
imagent/os_specific/scheduler.py — Have the operating system start Imagent at a time of day, and start it in a window of its own.

macOS: a launchd job of this user opens a small script in Terminal. The detour through Terminal gives the run a window where its progress can be
seen, and one lasting place for the permission to read the user's folders: macOS gives it to the app that started a program, and for a job
started by launchd directly that would be Python itself, asked for again after every Python update.

Windows and Linux: not yet (``supported`` is False).

The script stops being of use when Imagent is removed without ``imagent uninstall``. It notices that and removes the job and itself.
"""

from __future__ import annotations

import os
import platform
import plistlib
import shlex
import subprocess
import sys
from pathlib import Path

LABEL = "imagent-cli.scheduled-indexing"  # not com.apple.imagent, which is a part of macOS (Messages)
SCRIPT_PREFIX = "imagent-"


class SchedulerError(RuntimeError):
    """The operating system did not accept the job; the message says what it answered."""


def supported() -> bool:
    return platform.system() == "Darwin"


def _job_file() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _run(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SchedulerError(f"{Path(command[0]).name} could not be run ({type(exc).__name__}).") from exc


def _domain() -> str:
    return f"gui/{os.getuid()}"


def is_installed() -> bool:
    return supported() and _job_file().exists()


def install(folder: Path, days: frozenset[int], hour: int, minute: int) -> None:
    """Start ``imagent scheduled-run`` at ``hour``:``minute`` on each of ``days`` (0 is Monday), in place of what was set before.

    ``folder`` is where its script is kept. Raises ``SchedulerError`` when the system refuses; nothing is left behind then."""
    script = _write_script(folder, "scheduled-run", (), close_window=True)
    job = {
        "Label": LABEL,
        "ProgramArguments": ["/usr/bin/open", "-g", "-a", "Terminal", str(script)],  # -g: whatever the user is doing stays in front
        "StartCalendarInterval": [{"Weekday": (day + 1) % 7, "Hour": hour, "Minute": minute} for day in sorted(days)],  # launchd: 0 is Sunday
    }
    remove()
    path = _job_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(plistlib.dumps(job))
    except OSError as exc:
        raise SchedulerError(f"The job could not be written ({exc.strerror or exc}).") from exc
    answer = _run("/bin/launchctl", "bootstrap", _domain(), str(path))
    if answer.returncode != 0:
        path.unlink(missing_ok=True)
        raise SchedulerError(f"macOS did not accept the job ({answer.stderr.strip() or answer.returncode}).")


def remove() -> bool:
    """Take the job away; True if there was one. A run that is going on is not stopped."""
    if not is_installed():
        return False
    _run("/bin/launchctl", "bootout", f"{_domain()}/{LABEL}")  # fails when the job is not loaded, which is as good
    _job_file().unlink(missing_ok=True)
    return True


def open_window(folder: Path, name: str, arguments: tuple[str, ...], close_window: bool) -> None:
    """Run ``imagent scheduled-run`` with ``arguments`` now, in a window as the job would open it, without waiting for it."""
    script = _write_script(folder, name, arguments, close_window)
    answer = _run("/usr/bin/open", "-a", "Terminal", str(script))
    if answer.returncode != 0:
        raise SchedulerError(f"Terminal could not be opened ({answer.stderr.strip() or answer.returncode}).")


def _write_script(folder: Path, name: str, arguments: tuple[str, ...], close_window: bool) -> Path:
    path = folder / f"{SCRIPT_PREFIX}{name}.command"
    try:
        path.write_text(_script(arguments, close_window), encoding="utf-8")
        path.chmod(0o700)
    except OSError as exc:
        raise SchedulerError(f"Its script could not be written ({exc.strerror or exc}).") from exc
    return path


def _script(arguments: tuple[str, ...], close_window: bool) -> str:
    python = shlex.quote(sys.executable) + " -P"  # -P: a file called imagent.py in the folder the window starts in is not taken for Imagent
    lines = [
        "#!/bin/sh",
        "# Written by Imagent for scheduled indexing. Turn it off with: imagent settings",
        f"if ! {python} -c 'import imagent' 2>/dev/null; then",
        "  echo 'Imagent is not on this computer any more, so its scheduled indexing was turned off.'",
        f'  /bin/launchctl bootout "gui/$(id -u)/{LABEL}" 2>/dev/null',
        f"  rm -f {shlex.quote(str(_job_file()))} \"$0\"",
        "  exit 0",
        "fi",
        f"{python} -m imagent scheduled-run {shlex.join(arguments)}".rstrip(),
    ]
    if close_window:  # but not when it failed: the window then shows what happened
        lines += ["[ $? -eq 0 ] || exit 1", *_CLOSE_WINDOW]
    return "\n".join(lines) + "\n"


# Closes the window this script runs in, once the script has ended. The window is looked up while the script still runs: an ended window keeps
# the name of its terminal device, which macOS gives to a new window again, but of those with the same name only this one is busy.
_CLOSE_WINDOW = [
    "window=$(/usr/bin/osascript - \"$(tty)\" 2>/dev/null <<'END'",
    "on run arguments",
    '  tell application "Terminal"',
    "    repeat with oneWindow in windows",
    "      try",
    "        if (count of tabs of oneWindow) is 1 and busy of tab 1 of oneWindow and tty of tab 1 of oneWindow is (item 1 of arguments) then return id of oneWindow",
    "      end try",
    "    end repeat",
    "  end tell",
    "end run",
    "END",
    ")",
    '[ -n "$window" ] || exit 0',
    "nohup /bin/sh -c 'sleep 1; exec /usr/bin/osascript -e \"tell application \\\"Terminal\\\" to close window id $0 saving no\"' \"$window\" >/dev/null 2>&1 &",
]
