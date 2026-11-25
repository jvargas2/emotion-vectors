"""How much GPU memory is free, so model runs can refuse to start rather than crash.

The home GPU is shared with other programs (games, browsers). Every command that loads the
model first checks that at least NEED_GIB is free.
"""

from __future__ import annotations

import os
import subprocess

# Override with EV_NEED_GIB (the overnight queue uses 9: our runs peak at 8.9-9.4 GiB).
NEED_GIB = float(os.environ.get("EV_NEED_GIB", "10"))

# WSL's copy of nvidia-smi (the GPU is the Windows host's).
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def gpu_free_gib() -> float:
    """Free GPU memory as nvidia-smi sees it. Under WSL, torch.cuda.mem_get_info() does
    not count memory held by Windows processes (a game), so it over-reports."""
    out = subprocess.run(
        [NVIDIA_SMI, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    total, used = (float(x) for x in out.strip().split(","))
    return (total - used) / 1024
