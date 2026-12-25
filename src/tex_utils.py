"""Shared TeX toolchain helpers.

Single home for kpsewhich lookups, previously duplicated verbatim in
``src/analyzers/printed.py`` and ``src/assembler/latex_builder.py``.
"""

import functools
import subprocess
from typing import Optional


@functools.lru_cache(maxsize=None)
def font_file(name: str) -> Optional[str]:
    """A TeX Gyre file's path, where TeX is installed (kpsewhich).

    None when TeX is absent or the file is not installed.
    """
    try:
        path = subprocess.run(
            ["kpsewhich", name], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return path or None
