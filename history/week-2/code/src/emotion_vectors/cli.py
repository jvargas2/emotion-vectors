"""Small helpers shared by the command-line entry points."""

from __future__ import annotations

import sys


def line_buffered_stdout() -> None:
    """Flush stdout at every newline.

    When a run's output is redirected to a log file, Python buffers it in large blocks, so
    a long GPU run can show nothing in its log for half an hour. Every experiment CLI calls
    this first so progress lines appear as they are printed. (stories.py doesn't: its
    output is short and is piped by other tools, so it keeps the default.)"""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)
