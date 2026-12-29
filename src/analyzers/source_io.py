"""Reading the source file — the counterpart to access.py.

access.py reads KRM nodes already in memory; this module reads the document's
*origin*: resolving `doc.source_uri` back to a real PDF on disk, and turning a
rendered page into the small JPEG a vision agent is sent.

Both functions lived in page_agent, which made it a hidden dependency of
whatever else needed to render a page or find the source file — ocr and
api/app.py already reached into page_agent.rules for exactly this, and ocr
carried a same-named wrapper that did nothing but that import. Neither
function is a page_agent behaviour: PageAgentAnalyzer decides a page's role
and block types, not how source paths resolve or how pixmaps get encoded.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

from src.artifacts.store import sha256_file
from src.krm.models import KnowledgeDocument

# Measured against Qwen2.5-VL (RFC 0022): a 512px page answers in ~1.7s, a
# 900px one did not return within 180s — inference cost climbs steeply with
# visual tokens. Raise only against a timing measurement on the target GPU.
DEFAULT_JPEG_QUALITY = int(os.environ.get("KAE_VISION_JPEG_QUALITY", "30"))
DEFAULT_JPEG_MAX_DIM = int(os.environ.get("KAE_VISION_MAX_DIM", "512"))
_page_source: ContextVar[tuple[str, str] | None] = ContextVar("kae_page_source", default=None)


@contextmanager
def bound_page_source(uri: str, path: str):
    """Keep stable logical source IDs while analyzers read a local page view."""
    token = _page_source.set((uri, path))
    try:
        yield
    finally:
        _page_source.reset(token)


def pixmap_to_jpeg(
    pixmap: Any,
    quality: int = DEFAULT_JPEG_QUALITY,
    max_dim: int = DEFAULT_JPEG_MAX_DIM,
) -> bytes:
    import io
    from PIL import Image
    channels = getattr(pixmap, "n", 3)
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}.get(channels, "RGB")
    img = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) <= 0:
        raise ValueError("Cannot encode empty pixmap")
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _allowed_source_path(path: str) -> bool:
    raw = os.environ.get("KAE_ALLOWED_SOURCE_ROOTS", "").strip()
    if not raw:
        return True
    real = os.path.realpath(path)
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        root = os.path.realpath(os.path.abspath(entry))
        if os.path.commonpath([root, real]) == root:
            return True
    return False


def resolve_source_path(doc: KnowledgeDocument) -> Optional[str]:
    """Best-effort: resolve doc.source_uri to a local PDF file an agent can read.

    Handles sep://<provider>/<rel> (unknown provider id): tries every known
    SEP root; also file:// and absolute paths.
    """
    uri = doc.source_uri or ""
    binding = _page_source.get()
    if binding and binding[0] == uri:
        return binding[1]
    if uri.startswith("file://"):
        p = uri[len("file://"):]
        return p if os.path.exists(p) and _allowed_source_path(p) else None
    if uri.startswith("upload://"):
        # The upload is saved under its base name in its job's directory;
        # a name with "../" in it led out of the data root.
        filename = os.path.basename(uri.removeprefix("upload://"))
        ssd = os.environ.get("KAE_SSD_PATH", "/data/kae")
        if not filename or not os.path.isdir(ssd):
            return None
        ssd_real = os.path.realpath(os.path.abspath(ssd))
        candidates = []
        for d in sorted(os.listdir(ssd)):
            cand = os.path.join(ssd, d, filename)
            if not os.path.isfile(cand):
                continue
            if os.path.commonpath([ssd_real, os.path.realpath(cand)]) == ssd_real:
                candidates.append(cand)
        if not candidates:
            return None
        expected_sha = getattr(getattr(doc, "provenance_info", None), "source_sha256", "") or ""
        if expected_sha:
            for cand in candidates:
                try:
                    if sha256_file(cand) == expected_sha:
                        return cand
                except OSError:
                    continue
            # Never fall back to another job's file with the same filename.
            return None
        return candidates[0] if len(candidates) == 1 else None
    if uri.startswith("sep://"):
        try:
            _, rel = uri.removeprefix("sep://").split("/", 1)
        except ValueError:
            return None
        if not rel or rel.startswith(("/", "\\")) or os.path.isabs(rel):
            return None
        # Try both the env-configured SSD path and legacy /data/kae — SEP root
        # can move between deploys, but the file layout under it is stable.
        roots = [
            os.environ.get("KAE_SSD_PATH", "/data/kae"),
            "/data/kae", "/data/ssd",
        ]
        for root in roots:
            root_abs = os.path.abspath(root)
            root_real = os.path.realpath(root_abs)
            cand_abs = os.path.abspath(os.path.join(root_abs, rel))
            cand_real = os.path.realpath(cand_abs)
            # What a provider serves is inside its root (LocalFSProvider);
            # "sep://x/../../etc/..." and symlinks escaping root are rejected.
            if (
                os.path.commonpath([root_abs, cand_abs]) == root_abs
                and os.path.commonpath([root_real, cand_real]) == root_real
                and os.path.exists(cand_real)
            ):
                return cand_abs
        return None
    return uri if os.path.isabs(uri) and os.path.exists(uri) and _allowed_source_path(uri) else None
