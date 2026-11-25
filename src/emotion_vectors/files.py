"""Reading and writing JSON Lines files (one JSON object per line).

Stories, neutral dialogues and per-task results are all stored this way.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    """Every non-blank line of `path`, parsed."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write `rows` to `path`, one per line (overwrites)."""
    with Path(path).open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
