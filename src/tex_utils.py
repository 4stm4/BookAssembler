"""Shared TeX toolchain helpers.

Single home for kpsewhich lookups, previously duplicated verbatim in
``src/analyzers/printed.py`` and ``src/assembler/latex_builder.py``.
"""

from collections import OrderedDict
import subprocess
import threading
from typing import Optional

_FONT_CACHE_MAX = 128
_font_cache: "OrderedDict[str, Optional[str]]" = OrderedDict()
_font_cache_lock = threading.Lock()


def font_file(name: str) -> Optional[str]:
    """A TeX Gyre file's path, where TeX is installed (kpsewhich).

    None when TeX is absent or the file is not installed. Transient
    OSError/TimeoutExpired failures are not permanently cached.
    """
    if not name or name.startswith("-"):
        return None
    with _font_cache_lock:
        if name in _font_cache:
            _font_cache.move_to_end(name)
            return _font_cache[name]
    try:
        proc = subprocess.run(
            ["kpsewhich", "--", name], capture_output=True, text=True, timeout=10, check=True
        )
        result: Optional[str] = proc.stdout.strip() or None
    except subprocess.CalledProcessError:
        result = None
    except (OSError, subprocess.TimeoutExpired):
        return None
    with _font_cache_lock:
        _font_cache[name] = result
        _font_cache.move_to_end(name)
        while len(_font_cache) > _FONT_CACHE_MAX:
            _font_cache.popitem(last=False)
    return result


def _clear_font_cache() -> None:
    with _font_cache_lock:
        _font_cache.clear()


font_file.cache_clear = _clear_font_cache  # type: ignore[attr-defined]
