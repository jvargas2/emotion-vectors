"""Where things live in the repository.

Every module finds data and writes outputs relative to the repository root, so the code
works from any checkout and any working directory.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

# The emotion vectors written by run_extract and read by every test that steers.
VECTORS = OUTPUTS / "extract" / "vectors.npz"
