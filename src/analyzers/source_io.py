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
    modes = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}
    if channels not in modes:
        raise ValueError(f"Unsupported pixmap channel count: {channels}")
    if max(pixmap.width, pixmap.height) <= 0 or min(pixmap.width, pixmap.height) <= 0:
        raise ValueError("Cannot encode empty pixmap")
    img = Image.frombytes(modes[channels], (pixmap.width, pixmap.height), pixmap.samples)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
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
        real_p = os.path.realpath(p)
        return real_p if os.path.isfile(real_p) and _allowed_source_path(real_p) else None
    if uri.startswith("upload://"):
        # Preserve the job directory when present so upload://job_a/doc.pdf
        # never resolves to another job's file with the same base name.
        raw_rel = uri.removeprefix("upload://").replace("\\", "/")
        parts = [part for part in raw_rel.split("/") if part and part != "."]
        if not parts or any(part == ".." for part in parts):
            return None
        ssd = os.environ.get("KAE_SSD_PATH", "/data/kae")
        if not os.path.isdir(ssd):
            return None
        ssd_real = os.path.realpath(os.path.abspath(ssd))
        filename = parts[-1]
        if len(parts) >= 2:
            job_subdir = parts[0]
            cand = os.path.join(ssd_real, job_subdir, filename)
            cand_real = os.path.realpath(cand)
            candidates = (
                [cand_real]
                if os.path.isfile(cand_real)
                and os.path.commonpath([ssd_real, cand_real]) == ssd_real
                else []
            )
        else:
            candidates = []
            for d in sorted(os.listdir(ssd_real)):
                cand = os.path.join(ssd_real, d, filename)
                if not os.path.isfile(cand):
                    continue
                cand_real = os.path.realpath(cand)
                if os.path.commonpath([ssd_real, cand_real]) == ssd_real:
                    candidates.append(cand_real)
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
                and os.path.isfile(cand_real)
                and _allowed_source_path(cand_real)
            ):
                return cand_real
        return None
    if os.path.isabs(uri):
        real_uri = os.path.realpath(uri)
        return real_uri if os.path.isfile(real_uri) and _allowed_source_path(real_uri) else None
    return None
